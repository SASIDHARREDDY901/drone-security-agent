"""LangGraph pipeline: perceive -> remember -> decide -> act."""

import re
from pathlib import Path
from typing import Any, TypedDict

from langgraph.graph import END, START, StateGraph

import config
import db
import llm
import memory
import rules


class AgentState(TypedDict, total=False):
    scenario: str
    db_path: str
    use_live: bool
    api_key: str | None
    raw_frame: dict | None
    image_bytes: bytes | None
    image_mime_type: str | None
    image_name: str | None
    location: str
    timestamp: str
    altitude_m: float
    parsed_frame: dict
    history: list[dict]
    memory_hits: list[dict]
    decision: dict
    frame_id: int | None
    alert_id: int | None
    incident_updated: bool
    severity_escalated: bool
    explanation: str
    recommended_action: str
    llm_source: str
    model_used: str
    fallback_reason: str | None


def perceive_node(state: AgentState) -> dict[str, Any]:
    """Parse a simulated text frame or describe an uploaded image via Gemini Vision."""
    if state.get("image_bytes") is not None:
        vis = llm.describe_uploaded_image(
            image_bytes=state["image_bytes"],
            mime_type=state.get("image_mime_type") or "image/jpeg",
            location=state.get("location", "main_gate"),
            timestamp=state["timestamp"],
            altitude_m=float(state.get("altitude_m", 10.0)),
            image_name=state.get("image_name") or "upload.jpg",
            use_live=bool(state.get("use_live", True)),
            api_key=state.get("api_key"),
        )
        if vis.get("error"):
            raise ValueError(vis["error"])
        return {
            "parsed_frame": vis["frame"],
            "llm_source": vis["source"],
            "model_used": vis.get("model_used") or "demo",
            "fallback_reason": vis["fallback_reason"],
        }

    frame = dict(state["raw_frame"] or {})
    default_mode = "live" if (state.get("use_live") and (state.get("api_key") or llm.get_api_key())) else "demo"
    frame.setdefault("mode", default_mode)
    frame.setdefault("source", "simulated")
    return {
        "parsed_frame": frame,
        "llm_source": frame["mode"],
        "model_used": "demo" if frame["mode"] == "demo" else config.GEMINI_MODEL,
        "fallback_reason": None,
    }


def remember_node(state: AgentState) -> dict[str, Any]:
    """Load prior scenario history from SQLite and query Chroma vector memory."""
    db_path = state.get("db_path") or str(config.DB_PATH)
    scenario = state.get("scenario", "custom")
    parsed = state["parsed_frame"]

    history = [
        {
            "timestamp": f["timestamp"],
            "location": f["location"],
            "object_type": f["object_type"],
            "object_id": f["object_id"],
            "description": f["description"],
            "plate": f["plate"],
            "confidence": f["confidence"],
        }
        for f in db.get_frames(db_path=db_path, scenario=scenario)
    ]
    mem_mode = "live" if state.get("llm_source") == "live" else "demo"
    hits = memory.search_memory(
        query=parsed.get("raw_text", ""),
        scenario=scenario,
        n_results=3,
        mode=mem_mode,
        api_key=state.get("api_key"),
    )
    return {"history": history, "memory_hits": hits}


def decide_node(state: AgentState) -> dict[str, Any]:
    """Run deterministic Python alert rules (LLM never decides alerts or severity)."""
    decision = rules.evaluate_frame(state["parsed_frame"], state.get("history", []))
    return {"decision": decision}


def act_node(state: AgentState) -> dict[str, Any]:
    """Persist frame/incident in SQLite, index in Chroma, and explain ALL matched rules."""
    db_path = state.get("db_path") or str(config.DB_PATH)
    scenario = state.get("scenario", "custom")
    parsed = dict(state["parsed_frame"])
    use_live = bool(state.get("use_live", True))
    api_key = state.get("api_key")

    ingest_res = db.ingest_frame(
        parsed,
        scenario=scenario,
        db_path=db_path,
        explanation=None,
        recommended_action=None,
    )

    frame_record = dict(parsed)
    frame_record["id"] = ingest_res["frame_id"]
    frame_record["scenario"] = scenario
    mem_mode = "live" if (use_live and (api_key or llm.get_api_key())) else "demo"
    memory.index_frame(frame_record, mode=mem_mode, api_key=api_key)

    alert_id = ingest_res["alert_id"]
    explanation = ""
    recommended_action = ""
    source = state.get("llm_source", "demo")
    model_used = state.get("model_used", "demo")
    fallback_reason = state.get("fallback_reason")

    if alert_id is not None:
        incident = db.get_incident_by_id(alert_id, db_path=db_path)
        if incident is not None:
            exp_res = llm.generate_alert_explanation(
                incident,
                use_live=use_live,
                api_key=api_key,
            )
            explanation = exp_res["explanation"]
            recommended_action = exp_res["recommended_action"]
            source = exp_res["source"]
            model_used = exp_res.get("model_used") or source
            fallback_reason = exp_res["fallback_reason"] or fallback_reason
            db.update_incident_explanation(
                alert_id=alert_id,
                explanation=explanation,
                recommended_action=recommended_action,
                mode=source,
                model_used=model_used,
                db_path=db_path,
            )

    return {
        "frame_id": ingest_res["frame_id"],
        "alert_id": alert_id,
        "incident_updated": ingest_res["incident_updated"],
        "severity_escalated": ingest_res["severity_escalated"],
        "explanation": explanation,
        "recommended_action": recommended_action,
        "llm_source": source,
        "model_used": model_used,
        "fallback_reason": fallback_reason,
    }


def build_agent_graph():
    """Compile and return the LangGraph StateGraph."""
    graph = StateGraph(AgentState)
    graph.add_node("perceive", perceive_node)
    graph.add_node("remember", remember_node)
    graph.add_node("decide", decide_node)
    graph.add_node("act", act_node)

    graph.add_edge(START, "perceive")
    graph.add_edge("perceive", "remember")
    graph.add_edge("remember", "decide")
    graph.add_edge("decide", "act")
    graph.add_edge("act", END)
    return graph.compile()


AGENT_GRAPH = build_agent_graph()


def run_frame_pipeline(
    raw_frame: dict,
    scenario: str,
    db_path: Path | str = config.DB_PATH,
    use_live: bool = True,
    api_key: str | None = None,
) -> AgentState:
    """Process one simulated/text frame through perceive -> remember -> decide -> act."""
    return AGENT_GRAPH.invoke(
        {
            "scenario": scenario,
            "db_path": str(db_path),
            "use_live": use_live,
            "api_key": api_key,
            "raw_frame": raw_frame,
        }
    )


def run_image_pipeline(
    image_bytes: bytes,
    mime_type: str,
    image_name: str,
    location: str,
    timestamp: str,
    altitude_m: float,
    scenario: str,
    db_path: Path | str = config.DB_PATH,
    use_live: bool = True,
    api_key: str | None = None,
) -> AgentState:
    """Process an uploaded image through Vision -> remember -> rules -> incident."""
    return AGENT_GRAPH.invoke(
        {
            "scenario": scenario,
            "db_path": str(db_path),
            "use_live": use_live,
            "api_key": api_key,
            "image_bytes": image_bytes,
            "image_mime_type": mime_type,
            "image_name": image_name,
            "location": location,
            "timestamp": timestamp,
            "altitude_m": altitude_m,
        }
    )


_STOPWORDS = {
    "what", "when", "where", "who", "was", "were", "did", "does", "there",
    "any", "the", "a", "an", "at", "in", "on", "to", "for", "of", "is", "are",
    "seen", "show", "me", "tell", "about", "all", "have", "has", "had", "that",
    "this", "with", "from", "been", "by", "it", "my", "our", "last", "today",
    "tonight", "night", "day", "please", "find", "list", "check", "happened",
}


def ask_stored_events(
    question: str,
    scenario: str,
    db_path: Path | str = config.DB_PATH,
    use_live: bool = True,
    api_key: str | None = None,
) -> dict:
    """Search SQLite + Chroma for relevant events, then answer strictly from matches."""
    q_clean = question.strip()
    if not q_clean:
        return {
            "answer": "Please ask a question about stored drone events.",
            "source": "grounded_search",
            "fallback_reason": None,
            "matched_frames": [],
            "matched_incidents": [],
        }

    # Extract meaningful keywords to query SQLite search functions cleanly
    tokens = [
        t for t in re.findall(r"[a-zA-Z0-9-]+", q_clean.lower())
        if len(t) >= 3 and t not in _STOPWORDS
    ]

    # Severity / alert shortcut words
    q_low = q_clean.lower()
    matched_frames_map: dict[int, dict] = {}
    matched_incidents_map: dict[int, dict] = {}

    if any(w in q_low for w in ("alert", "incident", "high", "medium", "low", "loiter", "intruder")):
        sev = None
        if "high" in q_low:
            sev = "HIGH"
        elif "medium" in q_low:
            sev = "MEDIUM"
        elif "low" in q_low:
            sev = "LOW"
        for inc in db.search_alerts(severity=sev, scenario=scenario, db_path=db_path):
            matched_incidents_map[inc["id"]] = inc

    if any(w in q_low for w in ("everything", "summary", "overview", "all events")):
        for f in db.get_frames(db_path=db_path, scenario=scenario):
            matched_frames_map[f["id"]] = f
        for inc in db.get_alerts(db_path=db_path, scenario=scenario):
            matched_incidents_map[inc["id"]] = inc

    for tok in tokens:
        for f in db.search_frames(query=tok, scenario=scenario, db_path=db_path):
            matched_frames_map[f["id"]] = f
        for f in db.search_frames(location=tok, scenario=scenario, db_path=db_path):
            matched_frames_map[f["id"]] = f
        for inc in db.search_alerts(query=tok, scenario=scenario, db_path=db_path):
            matched_incidents_map[inc["id"]] = inc

    # Also query Chroma only if we actually found candidate keywords (avoid returning random hits)
    mem_hits = []
    if tokens and (matched_frames_map or matched_incidents_map):
        mem_mode = "live" if (use_live and (api_key or llm.get_api_key())) else "demo"
        mem_hits = memory.search_memory(
            query=q_clean,
            scenario=scenario,
            n_results=5,
            mode=mem_mode,
            api_key=api_key,
        )

    matched_frames = list(matched_frames_map.values())
    matched_incidents = list(matched_incidents_map.values())

    res = llm.answer_chat_question(
        question=q_clean,
        matched_frames=matched_frames,
        matched_incidents=matched_incidents,
        memory_hits=mem_hits,
        use_live=use_live,
        api_key=api_key,
    )
    res["matched_frames"] = matched_frames
    res["matched_incidents"] = matched_incidents
    return res
