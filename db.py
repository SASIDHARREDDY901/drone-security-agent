"""SQLite storage, rebuild-on-startup logic, and search helpers."""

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
                mode TEXT NOT NULL DEFAULT 'demo',
                FOREIGN KEY (frame_id) REFERENCES frames(id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS alerts (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                frame_id INTEGER NOT NULL,
                scenario TEXT NOT NULL,
                timestamp TEXT NOT NULL,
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
                FOREIGN KEY (frame_id) REFERENCES frames(id) ON DELETE CASCADE
            );
            """
        )


def ingest_frame(
    frame: dict,
    scenario: str = "custom",
    db_path: Path | str = config.DB_PATH,
    explanation: str | None = None,
    recommended_action: str | None = None,
) -> dict:
    """Evaluate rules for a frame, persist frame/log/alert in SQLite, and return result."""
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

        # Write event log entry
        if decision["alert"]:
            level = decision["severity"]
            log_msg = (
                f"[{level}] {frame['raw_text']} @ {frame['location']} "
                f"({decision['why_fired']})"
            )
        elif decision["is_known_van"]:
            level = "INFO"
            log_msg = (
                f"[LOG ONLY] Known delivery van '{frame.get('plate')}' at "
                f"{frame['location']} (daytime)."
            )
        else:
            level = "INFO"
            log_msg = f"[LOG] {frame['raw_text']} @ {frame['location']}."

        conn.execute(
            """
            INSERT INTO event_logs (frame_id, scenario, timestamp, level, message, mode)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (frame_id, scenario, frame["timestamp"], level, log_msg, mode),
        )

        alert_id = None
        if decision["alert"]:
            if explanation is None or recommended_action is None:
                if mode == "demo":
                    demo_exp, demo_act = scenarios.get_demo_explanation(
                        decision["rules_triggered"]
                    )
                    explanation = demo_exp if explanation is None else explanation
                    recommended_action = (
                        demo_act if recommended_action is None else recommended_action
                    )
                else:
                    explanation = explanation or ""
                    recommended_action = recommended_action or ""

            alert_cur = conn.execute(
                """
                INSERT INTO alerts (
                    frame_id, scenario, timestamp, location, severity,
                    rules_json, reasons_json, why_fired, needs_review,
                    status, explanation, recommended_action, mode
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 'open', ?, ?, ?)
                """,
                (
                    frame_id,
                    scenario,
                    frame["timestamp"],
                    frame["location"],
                    decision["severity"],
                    json.dumps(decision["rules_triggered"]),
                    json.dumps(decision["reasons"]),
                    decision["why_fired"],
                    int(decision["needs_review"]),
                    explanation,
                    recommended_action,
                    mode,
                ),
            )
            alert_id = alert_cur.lastrowid

    return {
        "frame_id": frame_id,
        "alert_id": alert_id,
        "decision": decision,
    }


def rebuild_from_scenario(
    scenario_name: str,
    db_path: Path | str = config.DB_PATH,
    mode: str = "demo",
) -> dict:
    """Drop/recreate SQLite tables and load one scenario from scratch."""
    init_db(db_path, rebuild=True)
    frames = scenarios.get_scenario_frames(scenario_name)
    alerts_raised = 0
    for frame in frames:
        frame["mode"] = mode
        result = ingest_frame(frame, scenario=scenario_name, db_path=db_path)
        if result["alert_id"] is not None:
            alerts_raised += 1
    return {
        "scenario": scenario_name,
        "frames_loaded": len(frames),
        "alerts_raised": alerts_raised,
    }


def rebuild_all_scenarios(
    db_path: Path | str = config.DB_PATH,
    mode: str = "demo",
) -> dict:
    """Drop/recreate SQLite tables and load all 3 sample scenarios cleanly."""
    init_db(db_path, rebuild=True)
    total_frames = 0
    total_alerts = 0
    for scenario_name in scenarios.SCENARIOS:
        frames = scenarios.get_scenario_frames(scenario_name)
        for frame in frames:
            frame["mode"] = mode
            result = ingest_frame(frame, scenario=scenario_name, db_path=db_path)
            total_frames += 1
            if result["alert_id"] is not None:
                total_alerts += 1
    return {
        "scenarios": list(scenarios.SCENARIOS.keys()),
        "frames_loaded": total_frames,
        "alerts_raised": total_alerts,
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
            f"SELECT * FROM alerts {where} ORDER BY timestamp ASC, id ASC",
            params,
        ).fetchall()
    return [_row_to_alert(r) for r in rows]


def update_alert_status(
    alert_id: int,
    new_status: str,
    db_path: Path | str = config.DB_PATH,
) -> bool:
    """Update an alert's status to open, confirmed, or dismissed."""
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
    """Search indexed frames by text/object, object_type, location, and time range.

    Supports both full timestamps ('2026-12-22 08:00:00') and time-of-day ('08:00').
    """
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
    """Search stored alerts by keyword, severity, status, or scenario."""
    clauses = []
    params: list = []

    if scenario:
        clauses.append("scenario = ?")
        params.append(scenario)

    if query and query.strip():
        like = f"%{query.strip().lower()}%"
        clauses.append(
            "(LOWER(why_fired) LIKE ? OR LOWER(location) LIKE ? "
            "OR LOWER(explanation) LIKE ?)"
        )
        params.extend([like, like, like])

    if severity and severity.strip().upper() not in ("", "ALL"):
        clauses.append("UPPER(severity) = ?")
        params.append(severity.strip().upper())

    if status and status.strip().lower() not in ("", "all"):
        clauses.append("LOWER(status) = ?")
        params.append(status.strip().lower())

    where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
    with get_connection(db_path) as conn:
        rows = conn.execute(
            f"SELECT * FROM alerts {where} ORDER BY timestamp ASC, id ASC",
            params,
        ).fetchall()
    return [_row_to_alert(r) for r in rows]
