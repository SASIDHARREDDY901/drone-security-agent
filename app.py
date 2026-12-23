"""Drone Security Analyst Agent — Black & Grey Streamlit Dashboard."""

from datetime import datetime

import pandas as pd
import streamlit as st

import agent
import config
import db
import llm
import memory

st.set_page_config(
    page_title="Drone Security Analyst",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="collapsed",
)

DEFAULT_SCENARIO = "night_intruder"

# Strict black & grey UI; color reserved ONLY for severity badges (always with text label)
CUSTOM_CSS = """
<style>
    .stApp {
        background-color: #0A0A0A;
        color: #F5F5F5;
    }
    section[data-testid="stSidebar"] {
        background-color: #111111;
        border-right: 1px solid #2E2E2E;
    }
    .stApp p, .stApp span, .stApp label, .stApp h1, .stApp h2, .stApp h3, .stApp h4 {
        color: #F5F5F5;
    }
    .muted {
        color: #A3A3A3 !important;
        font-size: 0.85rem;
    }
    .app-header {
        display: flex;
        flex-wrap: wrap;
        align-items: center;
        justify-content: space-between;
        gap: 0.75rem;
        padding-bottom: 0.75rem;
        border-bottom: 1px solid #2E2E2E;
        margin-bottom: 0.9rem;
    }
    .app-title {
        font-size: 1.45rem;
        font-weight: 700;
        color: #F5F5F5;
        margin: 0;
    }
    .mode-pill {
        display: inline-block;
        padding: 0.25rem 0.65rem;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 600;
        border: 1px solid #2E2E2E;
        background-color: #171717;
        color: #F5F5F5;
    }
    .card {
        background-color: #171717;
        border: 1px solid #2E2E2E;
        border-radius: 10px;
        padding: 0.85rem 1rem;
        margin-bottom: 0.65rem;
    }
    .kpi-card {
        background-color: #171717;
        border: 1px solid #2E2E2E;
        border-radius: 10px;
        padding: 0.7rem 0.9rem;
    }
    .kpi-label {
        color: #A3A3A3;
        font-size: 0.78rem;
        margin-bottom: 0.15rem;
    }
    .kpi-value {
        color: #F5F5F5;
        font-size: 1.4rem;
        font-weight: 700;
        line-height: 1.2;
    }
    .sev-badge {
        display: inline-block;
        padding: 0.14rem 0.5rem;
        border-radius: 6px;
        font-size: 0.74rem;
        font-weight: 700;
        letter-spacing: 0.03em;
        margin-right: 0.4rem;
    }
    .sev-HIGH {
        color: #FCA5A5;
        background-color: rgba(239, 68, 68, 0.16);
        border: 1px solid #EF4444;
    }
    .sev-MEDIUM {
        color: #FDBA74;
        background-color: rgba(249, 115, 22, 0.16);
        border: 1px solid #F97316;
    }
    .sev-LOW {
        color: #FDE047;
        background-color: rgba(234, 179, 8, 0.15);
        border: 1px solid #EAB308;
    }
    .neutral-pill {
        display: inline-block;
        padding: 0.14rem 0.48rem;
        border-radius: 6px;
        font-size: 0.72rem;
        font-weight: 600;
        color: #E5E5E5;
        background-color: #262626;
        border: 1px solid #3F3F3F;
        margin-left: 0.3rem;
    }
    /* Grey & white buttons, inputs, tabs (no blue/navy) */
    .stButton > button, .stFormSubmitButton > button {
        background-color: #262626 !important;
        color: #F5F5F5 !important;
        border: 1px solid #404040 !important;
        border-radius: 8px !important;
    }
    .stButton > button:hover, .stFormSubmitButton > button:hover {
        background-color: #3A3A3A !important;
        border-color: #737373 !important;
        color: #FFFFFF !important;
    }
    div[data-testid="stVerticalBlockBorderWrapper"] {
        background-color: #171717;
        border: 1px solid #2E2E2E !important;
        border-radius: 10px;
        padding: 0.25rem 0.45rem;
    }
    button[data-baseweb="tab"] {
        color: #A3A3A3 !important;
        border-bottom-color: transparent !important;
    }
    button[data-baseweb="tab"][aria-selected="true"] {
        color: #F5F5F5 !important;
        border-bottom: 2px solid #F5F5F5 !important;
    }
    div[data-baseweb="tab-highlight"] {
        background-color: #F5F5F5 !important;
    }
    div[data-baseweb="select"] > div,
    .stTextInput input,
    .stNumberInput input,
    .stChatInput textarea {
        background-color: #171717 !important;
        color: #F5F5F5 !important;
        border-color: #2E2E2E !important;
    }
    details[data-testid="stExpander"] {
        background-color: #141414;
        border: 1px solid #2E2E2E !important;
        border-radius: 8px;
    }
    div[data-testid="stChatMessage"] {
        background-color: #171717;
        border: 1px solid #2E2E2E;
        border-radius: 10px;
    }
</style>
"""

st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


def _format_duration(seconds: int) -> str:
    mins, secs = divmod(max(0, int(seconds)), 60)
    if mins > 0:
        return f"{mins}m {secs}s"
    return f"{secs}s"


@st.cache_resource
def _rebuild_on_startup() -> str:
    """Rebuild SQLite once per app startup from sample data."""
    db.rebuild_from_scenario(DEFAULT_SCENARIO, mode="demo")
    frames = db.get_frames(scenario=DEFAULT_SCENARIO)
    memory.rebuild_memory(frames, mode="demo", api_key=None)
    return DEFAULT_SCENARIO


def _rebuild_scenario(scenario_name: str, use_live: bool, api_key: str | None) -> None:
    """Rebuild SQLite + Chroma for the selected scenario, and refresh AI text if live."""
    effective_mode = "live" if (use_live and api_key) else "demo"
    db.rebuild_from_scenario(scenario_name, mode="demo")
    frames = db.get_frames(scenario=scenario_name)
    mem_res = memory.rebuild_memory(frames, mode=effective_mode, api_key=api_key)

    # Clear cached summary/chat for the new scenario
    st.session_state.pop("summary_cache", None)
    st.session_state["last_fallback_reason"] = bool(mem_res.get("error"))
    st.session_state["memory_collection"] = mem_res.get("collection") or "unavailable"
    st.session_state["memory_mode"] = mem_res.get("mode", "demo")

    if effective_mode == "live":
        # Ask Gemini to explain each grouped incident (covering ALL rules)
        incidents = db.get_alerts(scenario=scenario_name)
        for inc in incidents:
            exp = llm.generate_alert_explanation(inc, use_live=True, api_key=api_key)
            db.update_incident_explanation(
                alert_id=inc["id"],
                explanation=exp["explanation"],
                recommended_action=exp["recommended_action"],
                mode=exp["source"],
                model_used=exp.get("model_used") or exp["source"],
            )
            if exp["fallback_reason"]:
                st.session_state["last_fallback_reason"] = True


def _get_summary(scenario_name: str, frames: list[dict], incidents: list[dict], use_live: bool, api_key: str | None) -> dict:
    cache_key = f"{scenario_name}:{len(frames)}:{len(incidents)}:{use_live}:{bool(api_key)}"
    cached = st.session_state.get("summary_cache")
    if cached and cached.get("key") == cache_key:
        return cached["data"]
    data = llm.generate_scenario_summary(
        scenario_name=scenario_name,
        frames=frames,
        incidents=incidents,
        use_live=use_live,
        api_key=api_key,
    )
    st.session_state["summary_cache"] = {"key": cache_key, "data": data}
    return data


def _ensure_state() -> tuple[str, bool, str | None]:
    startup_scenario = _rebuild_on_startup()
    if "active_scenario" not in st.session_state:
        st.session_state["active_scenario"] = startup_scenario
    if "chat_history" not in st.session_state:
        st.session_state["chat_history"] = []
    if "memory_collection" not in st.session_state:
        st.session_state["memory_collection"] = config.CHROMA_COLLECTION_DEMO
    if "memory_mode" not in st.session_state:
        st.session_state["memory_mode"] = "demo"

    api_key = llm.get_api_key()
    if "use_live_toggle" not in st.session_state:
        st.session_state["use_live_toggle"] = bool(api_key)

    use_live = bool(api_key) and bool(st.session_state["use_live_toggle"])
    return st.session_state["active_scenario"], use_live, api_key


def main() -> None:
    active_scenario, use_live, api_key = _ensure_state()

    # Load data for summary & mode check
    frames = db.get_frames(scenario=active_scenario)
    incidents = db.get_alerts(scenario=active_scenario)
    logs = db.get_event_logs(scenario=active_scenario)

    summary_res = _get_summary(active_scenario, frames, incidents, use_live, api_key)
    effective_ai_live = use_live and summary_res["source"] == "live"
    active_model = summary_res.get("model_used") or "demo"
    fallback_note = summary_res.get("fallback_reason") or st.session_state.get("last_fallback_reason")

    if effective_ai_live:
        mode_text = f"LIVE MODE · {active_model}"
    elif api_key and use_live:
        mode_text = "DEMO FALLBACK · Live call failed"
    else:
        mode_text = "DEMO MODE · Saved outputs"

    # Top header with mode pill
    st.markdown(
        f'<div class="app-header">'
        f'<h1 class="app-title">Drone Security Analyst</h1>'
        f'<span class="mode-pill">{mode_text}</span>'
        f'</div>',
        unsafe_allow_html=True,
    )

    # Top scenario switcher bar (clear on both laptop and phone)
    scenario_keys = list(config.SCENARIO_LABELS.keys())
    ctrl1, ctrl2, ctrl3 = st.columns([3, 1.2, 1.2])
    with ctrl1:
        selected = st.selectbox(
            "Scenario",
            options=scenario_keys,
            index=scenario_keys.index(active_scenario),
            format_func=lambda k: config.SCENARIO_LABELS[k],
            label_visibility="collapsed",
        )
    with ctrl2:
        reset_clicked = st.button("Reset DB", width="stretch")
    with ctrl3:
        if api_key:
            toggle_label = "Switch to Demo" if use_live else "Switch to Live"
            if st.button(toggle_label, width="stretch"):
                st.session_state["use_live_toggle"] = not st.session_state["use_live_toggle"]
                _rebuild_scenario(selected, st.session_state["use_live_toggle"], api_key)
                st.rerun()
        else:
            st.markdown('<span class="muted">Add GEMINI_API_KEY for Live</span>', unsafe_allow_html=True)

    if selected != active_scenario:
        st.session_state["active_scenario"] = selected
        st.session_state["chat_history"] = []
        st.session_state.pop("last_upload_result", None)
        _rebuild_scenario(selected, use_live, api_key)
        st.rerun()

    if reset_clicked:
        st.session_state["chat_history"] = []
        st.session_state.pop("last_upload_result", None)
        _rebuild_scenario(active_scenario, use_live, api_key)
        st.rerun()

    if api_key and use_live and fallback_note:
        if effective_ai_live:
            note_msg = f"Primary model unavailable; answered by {active_model}."
        else:
            note_msg = "Live AI is temporarily unavailable. Showing saved Demo output."
        st.markdown(
            f'<div class="card"><span class="muted"><strong>Notice:</strong> '
            f'{note_msg}</span></div>',
            unsafe_allow_html=True,
        )

    # Sidebar: compact status + simulated frame tool
    with st.sidebar:
        st.markdown("### System Status")
        st.markdown(
            f'<div class="card">'
            f'<div class="kpi-label">AI Mode</div>'
            f'<div style="font-weight:600;margin-bottom:0.4rem;">{"LIVE" if effective_ai_live else "DEMO"}</div>'
            f'<div class="kpi-label">Model Answered</div>'
            f'<div style="font-size:0.85rem;margin-bottom:0.4rem;"><code>{active_model}</code></div>'
            f'<div class="kpi-label">Primary / Fallback</div>'
            f'<div style="font-size:0.78rem;color:#A3A3A3;margin-bottom:0.4rem;"><code>{" -> ".join(llm.get_model_chain())}</code></div>'
            f'<div class="kpi-label">Memory Collection</div>'
            f'<div style="font-size:0.82rem;"><code>{st.session_state["memory_collection"]}</code></div>'
            f'</div>',
            unsafe_allow_html=True,
        )

        st.markdown("### Add Simulated Frame")
        with st.form("add_frame_form", clear_on_submit=False):
            sim_time = st.text_input(
                "Timestamp",
                value=datetime.now().strftime("%Y-%m-%d 23:30:00"),
            )
            sim_loc = st.selectbox(
                "Location",
                ["main_gate", "driveway", "back_patio", "side_yard"],
            )
            sim_alt = st.number_input("Altitude (m)", value=10.0, min_value=1.0, max_value=120.0)
            sim_obj_type = st.selectbox("Object type", ["vehicle", "person", "unknown"])
            sim_obj_id = st.text_input("Object ID", value="person_test_01")
            sim_desc = st.text_input("Description", value="person in dark jacket")
            sim_plate = st.text_input("Plate (optional)", value="")
            sim_conf = st.slider("Confidence", 0.1, 1.0, 0.90, 0.05)
            sim_submit = st.form_submit_button("Run Pipeline", width="stretch")

        if sim_submit:
            raw_text = f"{sim_desc} at {sim_loc}" + (f", plate {sim_plate}" if sim_plate else "")
            res = agent.run_frame_pipeline(
                raw_frame={
                    "timestamp": sim_time.strip(),
                    "location": sim_loc,
                    "altitude_m": float(sim_alt),
                    "raw_text": raw_text,
                    "object_type": sim_obj_type,
                    "object_id": sim_obj_id.strip() or f"{sim_obj_type}_custom",
                    "description": sim_desc.strip(),
                    "plate": sim_plate.strip() or None,
                    "confidence": float(sim_conf),
                    "source": "simulated",
                    "mode": "live" if use_live else "demo",
                },
                scenario=active_scenario,
                use_live=use_live,
                api_key=api_key,
            )
            if res.get("fallback_reason"):
                st.session_state["last_fallback_reason"] = True
            st.rerun()

    # One-sentence summary card
    sum_label = f"LIVE · {active_model}" if summary_res["source"] == "live" else "DEMO summary (saved)"
    st.markdown(
        f'<div class="card">'
        f'<div class="kpi-label">One-sentence summary · {sum_label}</div>'
        f'<div style="color:#F5F5F5;font-size:0.95rem;">{summary_res["summary"]}</div>'
        f'</div>',
        unsafe_allow_html=True,
    )

    # KPI row
    open_count = sum(1 for i in incidents if i["status"] == "open")
    review_count = sum(1 for i in incidents if i["needs_review"])
    k1, k2, k3, k4 = st.columns(4)
    k1.markdown(f'<div class="kpi-card"><div class="kpi-label">Frames</div><div class="kpi-value">{len(frames)}</div></div>', unsafe_allow_html=True)
    k2.markdown(f'<div class="kpi-card"><div class="kpi-label">Incidents</div><div class="kpi-value">{len(incidents)}</div></div>', unsafe_allow_html=True)
    k3.markdown(f'<div class="kpi-card"><div class="kpi-label">Open</div><div class="kpi-value">{open_count}</div></div>', unsafe_allow_html=True)
    k4.markdown(f'<div class="kpi-card"><div class="kpi-label">Needs Review</div><div class="kpi-value">{review_count}</div></div>', unsafe_allow_html=True)

    st.markdown("<div style='height:0.65rem'></div>", unsafe_allow_html=True)

    tab_inc, tab_frames, tab_upload, tab_chat, tab_logs = st.tabs(
        ["Incidents", "Frames & Search", "Upload Image", "Chat", "Event Logs"]
    )

    # --- Incidents Tab ---
    with tab_inc:
        status_filter = st.radio(
            "Filter status",
            ["all", "open", "confirmed", "dismissed"],
            horizontal=True,
            label_visibility="collapsed",
        )
        visible_incidents = (
            incidents if status_filter == "all" else [i for i in incidents if i["status"] == status_filter]
        )

        if not visible_incidents:
            st.markdown('<div class="card"><span class="muted">No incidents match this filter.</span></div>', unsafe_allow_html=True)
        else:
            for inc in visible_incidents:
                sev = inc["severity"]
                review_pill = '<span class="neutral-pill">NEEDS REVIEW</span>' if inc["needs_review"] else ""
                inc_model = inc.get("model_used") or inc["mode"]
                src_pill = (
                    f'<span class="neutral-pill">LIVE · {inc_model}</span>'
                    if inc["mode"] == "live"
                    else '<span class="neutral-pill">DEMO</span>'
                )
                dur_text = _format_duration(inc["duration_seconds"])
                rules_text = ", ".join(inc["rules_triggered"])

                with st.container(border=True):
                    top_l, top_r = st.columns([3.2, 1.3])
                    with top_l:
                        st.markdown(
                            f'<span class="sev-badge sev-{sev}">{sev}</span>'
                            f'<strong>{inc["location"]}</strong>'
                            f'<span class="neutral-pill">{inc["status"].upper()}</span>'
                            f'{review_pill}{src_pill}',
                            unsafe_allow_html=True,
                        )
                        st.markdown(
                            f'<div class="muted" style="margin-top:0.2rem;">'
                            f'First: {inc["first_seen"]} · Last: {inc["last_seen"]} · '
                            f'Duration: {dur_text} · Frames: {inc["frame_count"]} · '
                            f'Rules: <code>{rules_text}</code>'
                            f'</div>',
                            unsafe_allow_html=True,
                        )
                    with top_r:
                        b1, b2 = st.columns(2)
                        if inc["status"] != "confirmed":
                            if b1.button("Confirm", key=f"c_{inc['id']}", width="stretch"):
                                db.update_alert_status(inc["id"], "confirmed")
                                st.rerun()
                        else:
                            if b1.button("Reopen", key=f"rc_{inc['id']}", width="stretch"):
                                db.update_alert_status(inc["id"], "open")
                                st.rerun()

                        if inc["status"] != "dismissed":
                            if b2.button("Dismiss", key=f"d_{inc['id']}", width="stretch"):
                                db.update_alert_status(inc["id"], "dismissed")
                                st.rerun()
                        else:
                            if b2.button("Reopen", key=f"rd_{inc['id']}", width="stretch"):
                                db.update_alert_status(inc["id"], "open")
                                st.rerun()

                    with st.expander("Why this fired"):
                        for reason in inc["reasons"]:
                            st.markdown(f"- {reason}")

                    if inc["explanation"]:
                        st.markdown(f'<div style="font-size:0.88rem;color:#E5E5E5;margin-top:0.15rem;"><strong>Explanation:</strong> {inc["explanation"]}</div>', unsafe_allow_html=True)
                    if inc["recommended_action"]:
                        st.markdown(f'<div style="font-size:0.88rem;color:#A3A3A3;margin-top:0.15rem;"><strong>Action:</strong> {inc["recommended_action"]}</div>', unsafe_allow_html=True)

    # --- Frame Index & Search Tab ---
    with tab_frames:
        s1, s2, s3, s4, s5 = st.columns([2, 1, 1, 1, 1])
        q_text = s1.text_input("Search object / plate / text", placeholder="e.g. Ford, DLV-4821, hoodie")
        q_type = s2.selectbox("Object type", ["all", "vehicle", "person", "unknown"])
        loc_opts = ["all"] + sorted({f["location"] for f in frames})
        q_loc = s3.selectbox("Location", loc_opts)
        q_start = s4.text_input("Start time", placeholder="08:00")
        q_end = s5.text_input("End time", placeholder="16:00")

        matches = db.search_frames(
            query=q_text,
            object_type=q_type,
            location=q_loc,
            start_time=q_start,
            end_time=q_end,
            scenario=active_scenario,
        )
        if not matches:
            st.markdown('<div class="card"><span class="muted">No stored frames match your search filters.</span></div>', unsafe_allow_html=True)
        else:
            df_frames = pd.DataFrame(matches)[
                [
                    "timestamp",
                    "location",
                    "altitude_m",
                    "object_type",
                    "object_id",
                    "plate",
                    "confidence",
                    "is_known_van",
                    "needs_review",
                    "raw_text",
                ]
            ]
            st.dataframe(df_frames, width="stretch", hide_index=True)

    # --- Image Upload Tab ---
    with tab_upload:
        st.markdown('<div class="muted" style="margin-bottom:0.5rem;">Upload a drone frame image. The vision model describes it, then deterministic Python rules check it.</div>', unsafe_allow_html=True)
        up_file = st.file_uploader("Choose an image", type=["jpg", "jpeg", "png", "webp"])
        u1, u2, u3 = st.columns(3)
        up_loc = u1.selectbox("Camera zone", ["main_gate", "driveway", "back_patio", "side_yard"], key="up_loc")
        up_time = u2.text_input("Capture time", value=datetime.now().strftime("%Y-%m-%d %H:%M:%S"), key="up_time")
        up_alt = u3.number_input("Altitude (m)", value=10.0, min_value=1.0, max_value=120.0, key="up_alt")

        if up_file is not None:
            raw_bytes = up_file.getvalue()
            is_valid, img_err = llm.validate_image_bytes(raw_bytes)
            if not is_valid:
                st.markdown(
                    f'<div class="card"><span class="muted"><strong>Could not read image:</strong> {img_err}</span></div>',
                    unsafe_allow_html=True,
                )
            else:
                st.image(raw_bytes, caption=up_file.name, width=380)
                if st.button("Analyze image with agent", width="content"):
                    with st.spinner("Running perceive -> remember -> decide -> act..."):
                        try:
                            res = agent.run_image_pipeline(
                                image_bytes=raw_bytes,
                                mime_type=up_file.type or "image/jpeg",
                                image_name=up_file.name,
                                location=up_loc,
                                timestamp=up_time.strip(),
                                altitude_m=float(up_alt),
                                scenario=active_scenario,
                                use_live=use_live,
                                api_key=api_key,
                            )
                            model_lbl = res.get("model_used") or "demo"
                            src_label = f"LIVE Vision · {model_lbl}" if res.get("llm_source") == "live" else "DEMO fallback"
                            parsed = res["parsed_frame"]
                            dec = res["decision"]
                            st.session_state["last_upload_result"] = {
                                "image_name": up_file.name,
                                "src_label": src_label,
                                "raw_text": parsed["raw_text"],
                                "object_type": parsed["object_type"],
                                "confidence_pct": int(parsed["confidence"] * 100),
                                "rule_result": f"Incident {dec['severity']}" if dec["alert"] else "Logged only (no incident)",
                                "used_fallback": bool(res.get("fallback_reason")),
                                "was_live": res.get("llm_source") == "live",
                            }
                            st.rerun()
                        except ValueError as exc:
                            st.markdown(
                                f'<div class="card"><span class="muted"><strong>Invalid image:</strong> {exc}</span></div>',
                                unsafe_allow_html=True,
                            )

        last_up = st.session_state.get("last_upload_result")
        if last_up:
            st.markdown(
                f'<div class="card">'
                f'<div class="kpi-label">Last analyzed: {last_up["image_name"]} · {last_up["src_label"]}</div>'
                f'<div><strong>Detected:</strong> {last_up["raw_text"]} '
                f'(type: <code>{last_up["object_type"]}</code>, conf: {last_up["confidence_pct"]}%)</div>'
                f'<div class="muted" style="margin-top:0.2rem;">'
                f'Rule result: {last_up["rule_result"]}'
                f'</div>'
                f'</div>',
                unsafe_allow_html=True,
            )
            if last_up["used_fallback"] and not last_up["was_live"]:
                st.markdown('<span class="muted">Live vision was temporarily unavailable; saved as low-confidence Demo fallback for review.</span>', unsafe_allow_html=True)

    # --- Chat Tab ---
    with tab_chat:
        st.markdown('<div class="muted" style="margin-bottom:0.5rem;">Ask about stored events. Answers come strictly from indexed records; if nothing matches, it says so.</div>', unsafe_allow_html=True)
        for msg in st.session_state["chat_history"]:
            with st.chat_message(msg["role"]):
                st.markdown(msg["content"])
                if msg.get("meta"):
                    st.markdown(f'<span class="muted">{msg["meta"]}</span>', unsafe_allow_html=True)

        user_q = st.chat_input("e.g. Was there a Ford F150 or any HIGH incidents?")
        if user_q:
            st.session_state["chat_history"].append({"role": "user", "content": user_q})
            ans = agent.ask_stored_events(
                question=user_q,
                scenario=active_scenario,
                use_live=use_live,
                api_key=api_key,
            )
            src = ans["source"].upper()
            model_used = ans.get("model_used") or ans["source"]
            meta = f"Source: {src} · Model: {model_used} · Matched {len(ans['matched_incidents'])} incident(s), {len(ans['matched_frames'])} frame(s)"
            if ans.get("fallback_reason") and ans["source"] != "live":
                meta += " · Live AI unavailable — answered from stored events"
            st.session_state["chat_history"].append(
                {"role": "assistant", "content": ans["answer"], "meta": meta}
            )
            st.rerun()

    # --- Event Logs Tab ---
    with tab_logs:
        if not logs:
            st.markdown('<div class="card"><span class="muted">No event logs recorded yet.</span></div>', unsafe_allow_html=True)
        else:
            df_logs = pd.DataFrame(logs)[["timestamp", "level", "mode", "message"]]
            st.dataframe(df_logs, width="stretch", hide_index=True)


if __name__ == "__main__":
    main()
