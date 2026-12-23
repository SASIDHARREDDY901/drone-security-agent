"""SQLite storage with incident grouping, rebuild-on-startup, and search helpers."""

import json
import sqlite3
from pathlib import Path

import config
import rules
import scenarios


def get_connection(db_path: Path | str = config.DB_PATH) -> sqlite3.Connection:
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    return conn


def init_db(db_path: Path | str = config.DB_PATH, rebuild: bool = False) -> None:
    """Create database tables. If rebuild=True, drop and recreate them cleanly."""
    with get_connection(db_path) as conn:
        if rebuild:
            conn.executescript(
                """
                DROP TABLE IF EXISTS alerts;
                DROP TABLE IF EXISTS event_logs;
                DROP TABLE IF EXISTS frames;
                """
            )
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS frames (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                scenario TEXT NOT NULL,
                timestamp TEXT NOT NULL,
                location TEXT NOT NULL,
                altitude_m REAL NOT NULL,
                raw_text TEXT NOT NULL,
                object_type TEXT NOT NULL,
                object_id TEXT NOT NULL,
                description TEXT NOT NULL,
                plate TEXT,
                confidence REAL NOT NULL,
                needs_review INTEGER NOT NULL DEFAULT 0,
                is_known_van INTEGER NOT NULL DEFAULT 0,
                source TEXT NOT NULL DEFAULT 'simulated',
                mode TEXT NOT NULL DEFAULT 'demo',
                image_name TEXT
            );

            CREATE TABLE IF NOT EXISTS event_logs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                frame_id INTEGER NOT NULL,
                scenario TEXT NOT NULL,
                timestamp TEXT NOT NULL,
                level TEXT NOT NULL,
                message TEXT NOT NULL,
                mode TEXT NOT NULL DEFAULT 'rules',
                FOREIGN KEY (frame_id) REFERENCES frames(id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS alerts (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                frame_id INTEGER NOT NULL,
                scenario TEXT NOT NULL,
                incident_key TEXT NOT NULL,
                timestamp TEXT NOT NULL,
                first_seen TEXT NOT NULL,
                last_seen TEXT NOT NULL,
                duration_seconds INTEGER NOT NULL DEFAULT 0,
                frame_count INTEGER NOT NULL DEFAULT 1,
                location TEXT NOT NULL,
                severity TEXT NOT NULL,
                rules_json TEXT NOT NULL,
                reasons_json TEXT NOT NULL,
                why_fired TEXT NOT NULL,
                needs_review INTEGER NOT NULL DEFAULT 0,
                status TEXT NOT NULL DEFAULT 'open',
                explanation TEXT NOT NULL DEFAULT '',
                recommended_action TEXT NOT NULL DEFAULT '',
                mode TEXT NOT NULL DEFAULT 'demo',
                model_used TEXT NOT NULL DEFAULT 'demo',
                FOREIGN KEY (frame_id) REFERENCES frames(id) ON DELETE CASCADE
            );
            """
        )
        # Ensure rule-generated event log rows always show mode='rules', even on legacy DBs
        conn.execute("UPDATE event_logs SET mode = 'rules' WHERE mode != 'rules'")


def _build_incident_key(frame: dict) -> str:
    """Stable key grouping repeated alerts for one person/vehicle in one zone."""
    obj_type = str(frame.get("object_type") or "unknown").strip().lower()
    loc = str(frame.get("location") or "").strip().lower()
    if obj_type == "vehicle":
        entity = rules.get_vehicle_key(frame).lower()
    else:
        entity = (
            str(frame.get("object_id") or "").strip().lower()
            or str(frame.get("description") or "").strip().lower()
            or "unknown"
        )
    return f"{obj_type}:{entity}:{loc}"


def _incident_gap_seconds(object_type: str) -> int:
    if str(object_type).strip().lower() == "vehicle":
        return config.VEHICLE_VISIT_GAP_SECONDS
    return config.LOITERING_MAX_GAP_SECONDS


def _merge_rules_and_reasons(
    existing_rules: list[str],
    existing_reasons: list[str],
    new_rules: list[str],
    new_reasons: list[str],
) -> tuple[list[str], list[str]]:
    """Keep all triggered rules; update reason text if a rule re-fires with newer details."""
    reason_map: dict[str, str] = {}
    for idx, rule_name in enumerate(existing_rules):
        if idx < len(existing_reasons):
            reason_map[rule_name] = existing_reasons[idx]
    for idx, rule_name in enumerate(new_rules):
        if idx < len(new_reasons):
            reason_map[rule_name] = new_reasons[idx]

    # Sort highest-severity rules first for consistent display
    rule_priority = {
        "night_gate_person": 3,
        "loitering": 2,
        "repeat_unknown_vehicle": 2,
        "known_van_night_review": 1,
        "low_confidence_review": 1,
    }
    merged_rules = sorted(
        reason_map.keys(),
        key=lambda r: rule_priority.get(r, 0),
        reverse=True,
    )
    merged_reasons = [reason_map[r] for r in merged_rules]
    return merged_rules, merged_reasons


def ingest_frame(
    frame: dict,
    scenario: str = "custom",
    db_path: Path | str = config.DB_PATH,
    explanation: str | None = None,
    recommended_action: str | None = None,
) -> dict:
    """Evaluate rules, store frame/log, and create or update a grouped incident."""
    init_db(db_path, rebuild=False)
    mode = frame.get("mode", "demo")

    with get_connection(db_path) as conn:
        history_rows = conn.execute(
            """
            SELECT timestamp, location, object_type, object_id, description, plate, confidence
            FROM frames
            WHERE scenario = ?
            ORDER BY timestamp ASC, id ASC
            """,
            (scenario,),
        ).fetchall()
        history = [dict(row) for row in history_rows]

        decision = rules.evaluate_frame(frame, history)

        cur = conn.execute(
            """
            INSERT INTO frames (
                scenario, timestamp, location, altitude_m, raw_text,
                object_type, object_id, description, plate, confidence,
                needs_review, is_known_van, source, mode, image_name
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                scenario,
                frame["timestamp"],
                frame["location"],
                float(frame.get("altitude_m", 0.0)),
                frame["raw_text"],
                frame.get("object_type", "unknown"),
                frame.get("object_id", ""),
                frame.get("description", ""),
                frame.get("plate"),
                float(frame.get("confidence", 1.0)),
                int(decision["needs_review"]),
                int(decision["is_known_van"]),
                frame.get("source", "simulated"),
                mode,
                frame.get("image_name"),
            ),
        )
        frame_id = cur.lastrowid

        # Write event log entry (rule-engine logs are always labeled "rules", not "demo")
        if decision["alert"]:
            level = decision["severity"]
            unv = "[UNVERIFIED] " if decision.get("is_unverified_van") else ""
            log_msg = (
                f"[{level}] {unv}{frame['raw_text']} @ {frame['location']} "
                f"({decision['why_fired']})"
            )
        elif decision["is_known_van"]:
            level = "INFO"
            log_msg = (
                f"[LOG ONLY] Known delivery van '{frame.get('plate')}' at "
                f"{frame['location']} (daytime)."
            )
        elif decision.get("is_unverified_van"):
            level = "INFO"
            log_msg = (
                f"[LOG] [UNVERIFIED] {frame['raw_text']} @ {frame['location']} "
                "(plate not on allowlist)."
            )
        else:
            level = "INFO"
            log_msg = f"[LOG] {frame['raw_text']} @ {frame['location']}."

        conn.execute(
            """
            INSERT INTO event_logs (frame_id, scenario, timestamp, level, message, mode)
            VALUES (?, ?, ?, ?, ?, 'rules')
            """,
            (frame_id, scenario, frame["timestamp"], level, log_msg),
        )

        alert_id = None
        incident_updated = False
        severity_escalated = False

        if decision["alert"]:
            incident_key = _build_incident_key(frame)
            max_gap = _incident_gap_seconds(frame.get("object_type", "unknown"))
            current_dt = rules.parse_timestamp(frame["timestamp"])

            existing_row = conn.execute(
                """
                SELECT * FROM alerts
                WHERE scenario = ? AND incident_key = ?
                ORDER BY last_seen DESC, id DESC
                LIMIT 1
                """,
                (scenario, incident_key),
            ).fetchone()

            reuse_existing = False
            if existing_row is not None:
                last_dt = rules.parse_timestamp(existing_row["last_seen"])
                gap = (current_dt - last_dt).total_seconds()
                if 0 <= gap <= max_gap:
                    reuse_existing = True

            if reuse_existing and existing_row is not None:
                alert_id = existing_row["id"]
                incident_updated = True
                old_rules = json.loads(existing_row["rules_json"])
                old_reasons = json.loads(existing_row["reasons_json"])
                merged_rules, merged_reasons = _merge_rules_and_reasons(
                    old_rules,
                    old_reasons,
                    decision["rules_triggered"],
                    decision["reasons"],
                )
                merged_why = " | ".join(merged_reasons)

                old_sev = existing_row["severity"]
                new_sev = decision["severity"]
                if config.SEVERITY_RANK[new_sev] > config.SEVERITY_RANK[old_sev]:
                    final_sev = new_sev
                    severity_escalated = True
                    # Severity rose -> reopen even if previously confirmed/dismissed
                    final_status = "open"
                else:
                    final_sev = old_sev
                    # Keep confirmed/dismissed/open status unchanged
                    final_status = existing_row["status"]

                first_dt = rules.parse_timestamp(existing_row["first_seen"])
                if decision.get("visit_first_seen"):
                    visit_dt = rules.parse_timestamp(decision["visit_first_seen"])
                    if visit_dt < first_dt:
                        first_dt = visit_dt
                final_first_seen = first_dt.strftime("%Y-%m-%d %H:%M:%S")
                duration_sec = max(0, int(round((current_dt - first_dt).total_seconds())))
                new_frame_count = max(
                    int(existing_row["frame_count"]) + 1,
                    int(decision.get("visit_frame_count") or 1),
                )
                merged_needs_review = int(
                    bool(existing_row["needs_review"]) or bool(decision["needs_review"])
                )

                # Update explanation & action so ALL merged rules are covered
                if explanation is None or recommended_action is None:
                    if mode == "demo":
                        demo_exp, demo_act = scenarios.get_demo_explanation(merged_rules)
                        final_exp = demo_exp if explanation is None else explanation
                        final_act = demo_act if recommended_action is None else recommended_action
                    else:
                        final_exp = existing_row["explanation"] if explanation is None else explanation
                        final_act = (
                            existing_row["recommended_action"]
                            if recommended_action is None
                            else recommended_action
                        )
                else:
                    final_exp = explanation
                    final_act = recommended_action

                conn.execute(
                    """
                    UPDATE alerts
                    SET frame_id = ?,
                        timestamp = ?,
                        first_seen = ?,
                        last_seen = ?,
                        duration_seconds = ?,
                        frame_count = ?,
                        severity = ?,
                        rules_json = ?,
                        reasons_json = ?,
                        why_fired = ?,
                        needs_review = ?,
                        status = ?,
                        explanation = ?,
                        recommended_action = ?,
                        mode = ?
                    WHERE id = ?
                    """,
                    (
                        frame_id,
                        frame["timestamp"],
                        final_first_seen,
                        frame["timestamp"],
                        duration_sec,
                        new_frame_count,
                        final_sev,
                        json.dumps(merged_rules),
                        json.dumps(merged_reasons),
                        merged_why,
                        merged_needs_review,
                        final_status,
                        final_exp,
                        final_act,
                        mode,
                        alert_id,
                    ),
                )
            else:
                # Start a brand new incident
                merged_rules = list(decision["rules_triggered"])
                if explanation is None or recommended_action is None:
                    if mode == "demo":
                        demo_exp, demo_act = scenarios.get_demo_explanation(merged_rules)
                        final_exp = demo_exp if explanation is None else explanation
                        final_act = demo_act if recommended_action is None else recommended_action
                    else:
                        final_exp = explanation or ""
                        final_act = recommended_action or ""
                else:
                    final_exp = explanation
                    final_act = recommended_action

                init_first_seen = frame["timestamp"]
                init_duration = 0
                init_frame_count = 1
                if decision.get("visit_first_seen"):
                    visit_dt = rules.parse_timestamp(decision["visit_first_seen"])
                    if visit_dt <= current_dt:
                        init_first_seen = visit_dt.strftime("%Y-%m-%d %H:%M:%S")
                        init_duration = max(0, int(round((current_dt - visit_dt).total_seconds())))
                        init_frame_count = max(1, int(decision.get("visit_frame_count") or 1))

                alert_cur = conn.execute(
                    """
                    INSERT INTO alerts (
                        frame_id, scenario, incident_key, timestamp,
                        first_seen, last_seen, duration_seconds, frame_count,
                        location, severity, rules_json, reasons_json,
                        why_fired, needs_review, status,
                        explanation, recommended_action, mode
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'open', ?, ?, ?)
                    """,
                    (
                        frame_id,
                        scenario,
                        incident_key,
                        frame["timestamp"],
                        init_first_seen,
                        frame["timestamp"],
                        init_duration,
                        init_frame_count,
                        frame["location"],
                        decision["severity"],
                        json.dumps(merged_rules),
                        json.dumps(decision["reasons"]),
                        decision["why_fired"],
                        int(decision["needs_review"]),
                        final_exp,
                        final_act,
                        mode,
                    ),
                )
                alert_id = alert_cur.lastrowid

    return {
        "frame_id": frame_id,
        "alert_id": alert_id,
        "incident_updated": incident_updated,
        "severity_escalated": severity_escalated,
        "decision": decision,
    }


def update_incident_explanation(
    alert_id: int,
    explanation: str,
    recommended_action: str,
    mode: str,
    model_used: str | None = None,
    db_path: Path | str = config.DB_PATH,
) -> bool:
    """Update an incident's explanation, recommended action, source mode, and model used."""
    resolved_model = model_used or ("demo" if mode == "demo" else config.GEMINI_MODEL)
    with get_connection(db_path) as conn:
        cur = conn.execute(
            """
            UPDATE alerts
            SET explanation = ?, recommended_action = ?, mode = ?, model_used = ?
            WHERE id = ?
            """,
            (explanation, recommended_action, mode, resolved_model, alert_id),
        )
        return cur.rowcount > 0


def get_incident_by_id(
    alert_id: int,
    db_path: Path | str = config.DB_PATH,
) -> dict | None:
    with get_connection(db_path) as conn:
        row = conn.execute("SELECT * FROM alerts WHERE id = ?", (alert_id,)).fetchone()
    return _row_to_alert(row) if row else None


def rebuild_from_scenario(
    scenario_name: str,
    db_path: Path | str = config.DB_PATH,
    mode: str = "demo",
) -> dict:
    """Drop/recreate SQLite tables and load one scenario from scratch."""
    init_db(db_path, rebuild=True)
    frames = scenarios.get_scenario_frames(scenario_name)
    for frame in frames:
        frame["mode"] = mode
        ingest_frame(frame, scenario=scenario_name, db_path=db_path)
    incidents_count = len(get_alerts(db_path=db_path, scenario=scenario_name))
    return {
        "scenario": scenario_name,
        "frames_loaded": len(frames),
        "alerts_raised": incidents_count,
    }


def rebuild_all_scenarios(
    db_path: Path | str = config.DB_PATH,
    mode: str = "demo",
) -> dict:
    """Drop/recreate SQLite tables and load all 3 sample scenarios cleanly."""
    init_db(db_path, rebuild=True)
    total_frames = 0
    for scenario_name in scenarios.SCENARIOS:
        frames = scenarios.get_scenario_frames(scenario_name)
        for frame in frames:
            frame["mode"] = mode
            ingest_frame(frame, scenario=scenario_name, db_path=db_path)
            total_frames += 1
    return {
        "scenarios": list(scenarios.SCENARIOS.keys()),
        "frames_loaded": total_frames,
        "alerts_raised": len(get_alerts(db_path=db_path)),
    }


def _row_to_alert(row: sqlite3.Row) -> dict:
    item = dict(row)
    item["rules_triggered"] = json.loads(item.pop("rules_json"))
    item["reasons"] = json.loads(item.pop("reasons_json"))
    item["needs_review"] = bool(item["needs_review"])
    return item


def get_frames(
    db_path: Path | str = config.DB_PATH,
    scenario: str | None = None,
) -> list[dict]:
    with get_connection(db_path) as conn:
        if scenario:
            rows = conn.execute(
                "SELECT * FROM frames WHERE scenario = ? ORDER BY timestamp ASC, id ASC",
                (scenario,),
            ).fetchall()
        else:
            rows = conn.execute(
                "SELECT * FROM frames ORDER BY timestamp ASC, id ASC"
            ).fetchall()
    result = []
    for r in rows:
        item = dict(r)
        item["needs_review"] = bool(item["needs_review"])
        item["is_known_van"] = bool(item["is_known_van"])
        result.append(item)
    return result


def get_event_logs(
    db_path: Path | str = config.DB_PATH,
    scenario: str | None = None,
) -> list[dict]:
    with get_connection(db_path) as conn:
        if scenario:
            rows = conn.execute(
                "SELECT * FROM event_logs WHERE scenario = ? ORDER BY timestamp ASC, id ASC",
                (scenario,),
            ).fetchall()
        else:
            rows = conn.execute(
                "SELECT * FROM event_logs ORDER BY timestamp ASC, id ASC"
            ).fetchall()
    return [dict(r) for r in rows]


def get_alerts(
    db_path: Path | str = config.DB_PATH,
    scenario: str | None = None,
    status: str | None = None,
) -> list[dict]:
    clauses = []
    params: list = []
    if scenario:
        clauses.append("scenario = ?")
        params.append(scenario)
    if status:
        clauses.append("status = ?")
        params.append(status)

    where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
    with get_connection(db_path) as conn:
        rows = conn.execute(
            f"SELECT * FROM alerts {where} ORDER BY last_seen DESC, id DESC",
            params,
        ).fetchall()
    return [_row_to_alert(r) for r in rows]


def update_alert_status(
    alert_id: int,
    new_status: str,
    db_path: Path | str = config.DB_PATH,
) -> bool:
    """Update an incident's status to open, confirmed, or dismissed."""
    if new_status not in config.ALERT_STATUSES:
        raise ValueError(
            f"Invalid status '{new_status}'. Expected one of {config.ALERT_STATUSES}."
        )
    with get_connection(db_path) as conn:
        cur = conn.execute(
            "UPDATE alerts SET status = ? WHERE id = ?",
            (new_status, alert_id),
        )
        return cur.rowcount > 0


def _is_time_only(value: str) -> bool:
    s = value.strip()
    return len(s) in (5, 8) and ":" in s and "-" not in s


def _pad_time(value: str, is_end: bool = False) -> str:
    s = value.strip()
    if len(s) == 5:  # HH:MM
        return f"{s}:59" if is_end else f"{s}:00"
    return s


def search_frames(
    query: str = "",
    object_type: str | None = None,
    location: str | None = None,
    start_time: str | None = None,
    end_time: str | None = None,
    scenario: str | None = None,
    db_path: Path | str = config.DB_PATH,
) -> list[dict]:
    """Search indexed frames by text/object, object_type, location, and time range."""
    clauses = []
    params: list = []

    if scenario:
        clauses.append("scenario = ?")
        params.append(scenario)

    if query and query.strip():
        like = f"%{query.strip().lower()}%"
        clauses.append(
            "(LOWER(raw_text) LIKE ? OR LOWER(description) LIKE ? "
            "OR LOWER(object_type) LIKE ? OR LOWER(COALESCE(plate, '')) LIKE ? "
            "OR LOWER(object_id) LIKE ?)"
        )
        params.extend([like, like, like, like, like])

    if object_type and object_type.strip().lower() not in ("", "all"):
        clauses.append("LOWER(object_type) = ?")
        params.append(object_type.strip().lower())

    if location and location.strip().lower() not in ("", "all"):
        clauses.append("LOWER(location) = ?")
        params.append(location.strip().lower())

    if start_time and start_time.strip():
        if _is_time_only(start_time):
            clauses.append("substr(timestamp, 12, 8) >= ?")
            params.append(_pad_time(start_time, is_end=False))
        else:
            clauses.append("timestamp >= ?")
            params.append(start_time.strip().replace("T", " "))

    if end_time and end_time.strip():
        if _is_time_only(end_time):
            clauses.append("substr(timestamp, 12, 8) <= ?")
            params.append(_pad_time(end_time, is_end=True))
        else:
            clauses.append("timestamp <= ?")
            params.append(end_time.strip().replace("T", " "))

    where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
    with get_connection(db_path) as conn:
        rows = conn.execute(
            f"SELECT * FROM frames {where} ORDER BY timestamp ASC, id ASC",
            params,
        ).fetchall()

    results = []
    for r in rows:
        item = dict(r)
        item["needs_review"] = bool(item["needs_review"])
        item["is_known_van"] = bool(item["is_known_van"])
        results.append(item)
    return results


def search_alerts(
    query: str = "",
    severity: str | None = None,
    status: str | None = None,
    scenario: str | None = None,
    db_path: Path | str = config.DB_PATH,
) -> list[dict]:
    """Search stored incidents by keyword, severity, status, or scenario."""
    clauses = []
    params: list = []

    if scenario:
        clauses.append("scenario = ?")
        params.append(scenario)

    if query and query.strip():
        like = f"%{query.strip().lower()}%"
        clauses.append(
            "(LOWER(why_fired) LIKE ? OR LOWER(location) LIKE ? "
            "OR LOWER(explanation) LIKE ? OR LOWER(incident_key) LIKE ?)"
        )
        params.extend([like, like, like, like])

    if severity and severity.strip().upper() not in ("", "ALL"):
        clauses.append("UPPER(severity) = ?")
        params.append(severity.strip().upper())

    if status and status.strip().lower() not in ("", "all"):
        clauses.append("LOWER(status) = ?")
        params.append(status.strip().lower())

    where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
    with get_connection(db_path) as conn:
        rows = conn.execute(
            f"SELECT * FROM alerts {where} ORDER BY last_seen DESC, id DESC",
            params,
        ).fetchall()
    return [_row_to_alert(r) for r in rows]
