"""Gemini LLM & Vision helpers with explicit Live/Demo labeling and safe fallback."""

import json
import os
import re
from typing import Any

import config
import scenarios


def get_api_key() -> str | None:
    """Read GEMINI_API_KEY from environment or Streamlit secrets (never logs it)."""
    env_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if env_key:
        return env_key
    try:
        import streamlit as st

        secret_key = str(st.secrets.get("GEMINI_API_KEY", "")).strip()
        if secret_key and secret_key != "your-gemini-api-key-here":
            return secret_key
    except Exception:
        pass
    return None


def _get_client(api_key: str):
    from google import genai

    return genai.Client(api_key=api_key)


def _extract_json(text: str) -> dict[str, Any]:
    """Extract the first JSON object from an LLM response."""
    cleaned = text.strip()
    match = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
    if match:
        cleaned = match.group(0)
    return json.loads(cleaned)


def test_live_connection(api_key: str | None = None) -> dict:
    """Run a tiny real call to config.GEMINI_MODEL to verify the API key works."""
    key = api_key or get_api_key()
    if not key:
        return {"ok": False, "model": config.GEMINI_MODEL, "error": "No GEMINI_API_KEY configured."}
    try:
        client = _get_client(key)
        resp = client.models.generate_content(
            model=config.GEMINI_MODEL,
            contents="Reply with the single word OK.",
        )
        reply = (resp.text or "").strip()
        return {"ok": True, "model": config.GEMINI_MODEL, "reply": reply, "error": None}
    except Exception as exc:
        return {"ok": False, "model": config.GEMINI_MODEL, "error": str(exc)}


def generate_alert_explanation(
    incident: dict,
    use_live: bool = True,
    api_key: str | None = None,
) -> dict:
    """Explain ALL rules matched by an incident and recommend actions.

    Never lets the LLM change severity or override deterministic rules.
    """
    rules_list = incident.get("rules_triggered", [])
    reasons_list = incident.get("reasons", [])
    demo_exp, demo_act = scenarios.get_demo_explanation(rules_list)

    key = (api_key or get_api_key()) if use_live else None
    if not key:
        return {
            "explanation": demo_exp,
            "recommended_action": demo_act,
            "source": "demo",
            "fallback_reason": "No GEMINI_API_KEY configured" if use_live else None,
        }

    prompt = (
        "You are a concise property drone security analyst. "
        "The deterministic rules engine ALREADY decided this incident; do NOT change its severity.\n"
        f"Severity: {incident.get('severity')}\n"
        f"Location: {incident.get('location')}\n"
        f"First seen: {incident.get('first_seen')}, Last seen: {incident.get('last_seen')}, "
        f"Frames: {incident.get('frame_count')}\n"
        f"Rules matched: {', '.join(rules_list)}\n"
        f"Exact reasons:\n- " + "\n- ".join(reasons_list) + "\n\n"
        "Respond with JSON only using keys \"explanation\" and \"recommended_action\". "
        "Your explanation AND recommended_action MUST explicitly cover EVERY rule matched above. "
        "Keep each field to 1-2 short sentences."
    )
    try:
        client = _get_client(key)
        resp = client.models.generate_content(model=config.GEMINI_MODEL, contents=prompt)
        data = _extract_json(resp.text or "{}")
        exp = str(data.get("explanation", "")).strip()
        act = str(data.get("recommended_action", "")).strip()
        if not exp or not act:
            raise ValueError("Empty explanation or action in model response.")
        return {
            "explanation": exp,
            "recommended_action": act,
            "source": "live",
            "fallback_reason": None,
        }
    except Exception as exc:
        return {
            "explanation": demo_exp,
            "recommended_action": demo_act,
            "source": "demo",
            "fallback_reason": str(exc),
        }


def generate_scenario_summary(
    scenario_name: str,
    frames: list[dict],
    incidents: list[dict],
    use_live: bool = True,
    api_key: str | None = None,
) -> dict:
    """Return a one-sentence summary of the stored frames and incidents."""
    demo_summary = scenarios.DEMO_SCENARIO_SUMMARIES.get(
        scenario_name,
        f"[DEMO] {len(frames)} frames indexed and {len(incidents)} incidents raised.",
    )
    key = (api_key or get_api_key()) if use_live else None
    if not key:
        return {
            "summary": demo_summary,
            "source": "demo",
            "fallback_reason": "No GEMINI_API_KEY configured" if use_live else None,
        }

    frame_lines = [
        f"- {f['timestamp']} | {f['location']} | {f['raw_text']} (conf {int(f['confidence']*100)}%)"
        for f in frames[:20]
    ]
    inc_lines = [
        f"- {i['severity']} | {i['location']} | {i['first_seen']} to {i['last_seen']} "
        f"| {i['frame_count']} frames | rules: {', '.join(i['rules_triggered'])}"
        for i in incidents
    ] or ["- None"]

    prompt = (
        "Write exactly ONE short plain-English sentence summarizing this property drone log. "
        "Do not invent facts not listed below.\n"
        f"Frames ({len(frames)}):\n" + "\n".join(frame_lines) + "\n"
        f"Incidents ({len(incidents)}):\n" + "\n".join(inc_lines)
    )
    try:
        client = _get_client(key)
        resp = client.models.generate_content(model=config.GEMINI_MODEL, contents=prompt)
        summary = (resp.text or "").strip().replace("\n", " ")
        if not summary:
            raise ValueError("Empty summary from model.")
        return {"summary": summary, "source": "live", "fallback_reason": None}
    except Exception as exc:
        return {
            "summary": demo_summary,
            "source": "demo",
            "fallback_reason": str(exc),
        }


def describe_uploaded_image(
    image_bytes: bytes,
    mime_type: str,
    location: str,
    timestamp: str,
    altitude_m: float,
    image_name: str = "upload.jpg",
    use_live: bool = True,
    api_key: str | None = None,
) -> dict:
    """Describe an uploaded image with Gemini Vision (or Demo fallback) into a frame dict."""
    fallback_frame = {
        "timestamp": timestamp,
        "location": location,
        "altitude_m": float(altitude_m),
        "raw_text": f"[DEMO] Unverified uploaded image '{image_name}' at {location} (no live vision call).",
        "object_type": "unknown",
        "object_id": f"upload_{re.sub(r'[^a-z0-9]+', '_', image_name.lower()).strip('_')}",
        "description": f"uploaded image {image_name}",
        "plate": None,
        "confidence": 0.45,  # Low confidence -> triggers human review honestly
        "source": "vision_demo",
        "mode": "demo",
        "image_name": image_name,
    }

    key = (api_key or get_api_key()) if use_live else None
    if not key:
        return {
            "frame": fallback_frame,
            "source": "demo",
            "fallback_reason": "No GEMINI_API_KEY configured" if use_live else None,
        }

    try:
        from google.genai import types

        client = _get_client(key)
        prompt = (
            "Describe the main security-relevant subject in this drone image. "
            "Respond with JSON ONLY using these exact keys:\n"
            '{"description": "short factual description", '
            '"object_type": "person|vehicle|unknown", '
            '"object_id": "short_stable_label", '
            '"plate": null or "PLATE-STRING", '
            '"confidence": 0.0 to 1.0}'
        )
        part = types.Part.from_bytes(data=image_bytes, mime_type=mime_type)
        resp = client.models.generate_content(
            model=config.GEMINI_MODEL,
            contents=[part, prompt],
        )
        data = _extract_json(resp.text or "{}")
        obj_type = str(data.get("object_type", "unknown")).strip().lower()
        if obj_type not in ("person", "vehicle", "unknown"):
            obj_type = "unknown"
        desc = str(data.get("description", "unclassified object")).strip()
        plate_val = data.get("plate")
        plate = str(plate_val).strip() if plate_val else None
        conf = max(0.0, min(1.0, float(data.get("confidence", 0.5))))
        obj_id = str(data.get("object_id") or f"{obj_type}_vision_01").strip()

        frame = {
            "timestamp": timestamp,
            "location": location,
            "altitude_m": float(altitude_m),
            "raw_text": f"{desc} at {location}" + (f", plate {plate}" if plate else ""),
            "object_type": obj_type,
            "object_id": obj_id,
            "description": desc,
            "plate": plate,
            "confidence": conf,
            "source": "vision_live",
            "mode": "live",
            "image_name": image_name,
        }
        return {"frame": frame, "source": "live", "fallback_reason": None}
    except Exception as exc:
        return {
            "frame": fallback_frame,
            "source": "demo",
            "fallback_reason": str(exc),
        }


def answer_chat_question(
    question: str,
    matched_frames: list[dict],
    matched_incidents: list[dict],
    memory_hits: list[dict],
    use_live: bool = True,
    api_key: str | None = None,
) -> dict:
    """Answer a question strictly from stored events; say clearly when there is no data."""
    if not matched_frames and not matched_incidents and not memory_hits:
        return {
            "answer": "I don't have any stored events matching that question.",
            "source": "grounded_search",
            "fallback_reason": None,
        }

    # Build factual fallback answer directly from stored SQLite records
    lines = ["[DEMO] Based on stored events:"]
    for inc in matched_incidents[:4]:
        lines.append(
            f"- Incident #{inc['id']} ({inc['severity']}, {inc['status']}): "
            f"{inc['location']} from {inc['first_seen']} to {inc['last_seen']} "
            f"({inc['frame_count']} frames). Rules: {', '.join(inc['rules_triggered'])}."
        )
    for f in matched_frames[:5]:
        lines.append(f"- Frame {f['timestamp']} @ {f['location']}: {f['raw_text']}")
    demo_answer = "\n".join(lines)

    key = (api_key or get_api_key()) if use_live else None
    if not key:
        return {
            "answer": demo_answer,
            "source": "demo",
            "fallback_reason": "No GEMINI_API_KEY configured" if use_live else None,
        }

    context_parts = []
    if matched_incidents:
        context_parts.append(
            "INCIDENTS:\n"
            + "\n".join(
                f"- #{i['id']} | {i['severity']} | {i['status']} | {i['location']} | "
                f"{i['first_seen']} to {i['last_seen']} ({i['frame_count']} frames) | "
                f"why: {i['why_fired']}"
                for i in matched_incidents[:8]
            )
        )
    if matched_frames:
        context_parts.append(
            "FRAMES:\n"
            + "\n".join(
                f"- {f['timestamp']} | {f['location']} | alt {f['altitude_m']}m | "
                f"{f['raw_text']} | conf {int(f['confidence']*100)}%"
                for f in matched_frames[:10]
            )
        )
    if memory_hits:
        context_parts.append(
            "SIMILAR MEMORY HITS:\n"
            + "\n".join(f"- {m['document']}" for m in memory_hits[:5])
        )

    prompt = (
        "Answer the user's question ONLY using the stored security events below. "
        "If the events do not answer the question, say clearly that there is no matching data. "
        "Keep it concise and factual.\n\n"
        f"Question: {question}\n\n"
        + "\n\n".join(context_parts)
    )
    try:
        client = _get_client(key)
        resp = client.models.generate_content(model=config.GEMINI_MODEL, contents=prompt)
        answer = (resp.text or "").strip()
        if not answer:
            raise ValueError("Empty chat response from model.")
        return {"answer": answer, "source": "live", "fallback_reason": None}
    except Exception as exc:
        return {
            "answer": demo_answer,
            "source": "demo",
            "fallback_reason": str(exc),
        }
