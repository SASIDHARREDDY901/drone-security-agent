"""Drone Security Analyst Agent — Streamlit Dashboard (Phase 2)."""

import os
from datetime import datetime

import pandas as pd
import streamlit as st

import config
import db
import scenarios

st.set_page_config(
    page_title="Drone Security Analyst Agent",
    page_icon="🛡️",
    layout="wide",
)

DEFAULT_SCENARIO = "night_intruder"
SEVERITY_ICON = {"HIGH": "🔴", "MEDIUM": "🟠", "LOW": "🟡"}


def _has_api_key() -> bool:
    """Check whether a Gemini API key is configured without exposing it."""
    if os.environ.get("GEMINI_API_KEY"):
        return True
    try:
        return bool(st.secrets.get("GEMINI_API_KEY"))
    except Exception:
        return False


@st.cache_resource
def _rebuild_db_on_startup() -> str:
    """Rebuild SQLite once per app server startup from sample data."""
    db.rebuild_from_scenario(DEFAULT_SCENARIO, mode="demo")
    return DEFAULT_SCENARIO


def _render_mode_banner() -> None:
    """Always show clearly whether the app is in Demo or Live mode."""
    key_present = _has_api_key()
    # Phase 2 uses deterministic rules + saved Demo explanations only.
    # Live Gemini/LangGraph wiring is added in Phase 3.
    st.warning(
        "**DEMO MODE** — Saved summaries & alert explanations are displayed (no live LLM calls). "
        "Alert rules themselves always run live in deterministic Python code."
        + (
            " *(Gemini API key detected; live AI connects in Phase 3.)*"
            if key_present
            else " *(No GEMINI_API_KEY configured.)*"
        )
    )


def _ensure_session_scenario() -> str:
    startup_scenario = _rebuild_db_on_startup()
    if "active_scenario" not in st.session_state:
        st.session_state["active_scenario"] = startup_scenario
    return st.session_state["active_scenario"]


def main() -> None:
    active_scenario = _ensure_session_scenario()

    st.title("Drone Security Analyst Agent")
    _render_mode_banner()

    # Sidebar: mode badge, scenario selector, rebuild button, quick simulator
    with st.sidebar:
        st.markdown("### Status")
        st.info("**Mode:** DEMO (saved outputs)\n\n**Model config:** `" + config.GEMINI_MODEL + "`")

        st.markdown("### Scenario")
        scenario_keys = list(config.SCENARIO_LABELS.keys())
        selected = st.selectbox(
            "Choose a scenario",
            options=scenario_keys,
            index=scenario_keys.index(active_scenario),
            format_func=lambda k: config.SCENARIO_LABELS[k],
        )
        if selected != active_scenario:
            db.rebuild_from_scenario(selected, mode="demo")
            st.session_state["active_scenario"] = selected
            st.rerun()

        if st.button("Reset / Rebuild DB", width="stretch"):
            db.rebuild_from_scenario(selected, mode="demo")
            st.success("Database rebuilt from sample data.")
            st.rerun()

        st.divider()
        with st.expander("Add simulated frame"):
            with st.form("add_frame_form", clear_on_submit=False):
                sim_time = st.text_input(
                    "Timestamp (YYYY-MM-DD HH:MM:SS)",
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
                submitted = st.form_submit_button("Ingest frame", width="stretch")

            if submitted:
                raw_text = f"{sim_desc} at {sim_loc}" + (f", plate {sim_plate}" if sim_plate else "")
                result = db.ingest_frame(
                    {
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
                        "mode": "demo",
                    },
                    scenario=active_scenario,
                )
                if result["decision"]["alert"]:
                    st.error(f"Alert fired: {result['decision']['severity']}")
                else:
                    st.success("Logged (no alert fired).")
                st.rerun()

    # Load current data
    frames = db.get_frames(scenario=active_scenario)
    alerts = db.get_alerts(scenario=active_scenario)
    logs = db.get_event_logs(scenario=active_scenario)

    open_alerts = sum(1 for a in alerts if a["status"] == "open")
    review_count = sum(1 for f in frames if f["needs_review"])

    # One-sentence scenario summary (saved Demo output)
    st.markdown("#### One-Sentence Summary *(saved Demo output)*")
    st.info(scenarios.DEMO_SCENARIO_SUMMARIES.get(active_scenario, "[DEMO] No summary available."))

    # KPI row
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Frames Indexed", len(frames))
    c2.metric("Alerts Raised", len(alerts))
    c3.metric("Open Alerts", open_alerts)
    c4.metric("Needs Human Review", review_count)

    tab_alerts, tab_frames, tab_logs = st.tabs(["Alerts", "Frame Index & Search", "Event Logs"])

    # --- Alerts Tab ---
    with tab_alerts:
        status_filter = st.radio(
            "Filter by status",
            ["all", "open", "confirmed", "dismissed"],
            horizontal=True,
        )
        filtered_alerts = (
            alerts if status_filter == "all" else [a for a in alerts if a["status"] == status_filter]
        )

        if not filtered_alerts:
            st.success("No alerts match this filter.")
        else:
            for alert in filtered_alerts:
                icon = SEVERITY_ICON.get(alert["severity"], "⚪")
                review_badge = " | NEEDS HUMAN REVIEW" if alert["needs_review"] else ""
                with st.container(border=True):
                    top_left, top_right = st.columns([3, 1])
                    with top_left:
                        st.markdown(
                            f"**{icon} {alert['severity']}** — `{alert['location']}` "
                            f"at `{alert['timestamp']}`{review_badge}"
                        )
                        st.caption(
                            f"Status: **{alert['status'].upper()}** | "
                            f"Rules: `{', '.join(alert['rules_triggered'])}` | "
                            f"Explanation source: **DEMO (saved)**"
                        )
                    with top_right:
                        b1, b2 = st.columns(2)
                        if alert["status"] != "confirmed":
                            if b1.button("Confirm", key=f"confirm_{alert['id']}", width="stretch"):
                                db.update_alert_status(alert["id"], "confirmed")
                                st.rerun()
                        else:
                            if b1.button("Reopen", key=f"reopen_c_{alert['id']}", width="stretch"):
                                db.update_alert_status(alert["id"], "open")
                                st.rerun()

                        if alert["status"] != "dismissed":
                            if b2.button("Dismiss", key=f"dismiss_{alert['id']}", width="stretch"):
                                db.update_alert_status(alert["id"], "dismissed")
                                st.rerun()
                        else:
                            if b2.button("Reopen", key=f"reopen_d_{alert['id']}", width="stretch"):
                                db.update_alert_status(alert["id"], "open")
                                st.rerun()

                    with st.expander("Why this fired"):
                        for reason in alert["reasons"]:
                            st.markdown(f"- {reason}")

                    if alert["explanation"]:
                        st.markdown(f"**Explanation:** {alert['explanation']}")
                    if alert["recommended_action"]:
                        st.markdown(f"**Recommended action:** {alert['recommended_action']}")

    # --- Frame Index & Search Tab ---
    with tab_frames:
        f1, f2, f3, f4, f5 = st.columns([2, 1, 1, 1, 1])
        q_text = f1.text_input("Search text / object / plate", placeholder="e.g. Ford, DLV-4821, hoodie")
        q_type = f2.selectbox("Object type", ["all", "vehicle", "person", "unknown"])
        locations = ["all"] + sorted({f["location"] for f in frames})
        q_loc = f3.selectbox("Location", locations)
        q_start = f4.text_input("Start time", placeholder="08:00")
        q_end = f5.text_input("End time", placeholder="16:00")

        matches = db.search_frames(
            query=q_text,
            object_type=q_type,
            location=q_loc,
            start_time=q_start,
            end_time=q_end,
            scenario=active_scenario,
        )

        if not matches:
            st.info("No stored frames match your search filters.")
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

    # --- Event Logs Tab ---
    with tab_logs:
        if not logs:
            st.info("No event logs recorded yet.")
        else:
            df_logs = pd.DataFrame(logs)[["timestamp", "level", "mode", "message"]]
            st.dataframe(df_logs, width="stretch", hide_index=True)


if __name__ == "__main__":
    main()
