"""Deterministic alert rules engine (no LLM involvement).

The rules in this module decide whether an alert fires, its severity, whether
human review is needed, and the exact reasons ("why this fired").
"""

from datetime import datetime
import re

import config


def parse_timestamp(ts: str | datetime) -> datetime:
    """Parse an ISO-like timestamp string ('YYYY-MM-DD HH:MM:SS') into datetime."""
    if isinstance(ts, datetime):
        return ts
    cleaned = str(ts).strip().replace("T", " ")
    for fmt in ("%Y-%m-%d %H:%M:%S", "%Y-%m-%d %H:%M"):
        try:
            return datetime.strptime(cleaned, fmt)
        except ValueError:
            continue
    return datetime.fromisoformat(cleaned)


def is_night_time(ts: str | datetime) -> bool:
    """Return True if timestamp falls within 22:00 (inclusive) to 05:00 (exclusive)."""
    dt = parse_timestamp(ts)
    return dt.hour >= config.NIGHT_START_HOUR or dt.hour < config.NIGHT_END_HOUR


def _normalize_text(value: str | None) -> str:
    if not value:
        return ""
    return re.sub(r"\s+", " ", value.strip().lower())


def _normalize_plate(value: str | None) -> str:
    if not value:
        return ""
    return re.sub(r"\s+", "", value.strip().upper())


def is_known_delivery_van(plate: str | None, description: str | None) -> bool:
    """Return True ONLY when BOTH plate AND description match an allowlisted van.

    A brand name alone (e.g., "FedEx" or "UPS") never passes this check.
    """
    norm_plate = _normalize_plate(plate)
    norm_desc = _normalize_text(description)
    if not norm_plate or not norm_desc:
        return False

    for van in config.KNOWN_DELIVERY_VANS:
        if (
            _normalize_plate(van["plate"]) == norm_plate
            and _normalize_text(van["description"]) == norm_desc
        ):
            return True
    return False


_DELIVERY_BRAND_KEYWORDS = ("fedex", "ups", "dhl", "amazon", "usps", "delivery van")


def is_unverified_branded_van(
    plate: str | None,
    description: str | None,
    raw_text: str | None = None,
) -> bool:
    """Return True if a vehicle looks like a delivery/branded van but is NOT on the allowlist."""
    if is_known_delivery_van(plate, description):
        return False
    combined = f"{_normalize_text(description)} {_normalize_text(raw_text)}"
    return any(kw in combined for kw in _DELIVERY_BRAND_KEYWORDS)


def get_vehicle_key(frame: dict) -> str:
    """Build a stable key to count repeat sightings of the same vehicle."""
    plate = _normalize_plate(frame.get("plate"))
    if plate:
        return plate
    desc = _normalize_text(frame.get("description") or frame.get("raw_text"))
    if desc:
        return desc
    return _normalize_text(frame.get("object_id")) or "unknown_vehicle"


def _format_duration(seconds: float) -> str:
    total = int(round(seconds))
    mins, secs = divmod(total, 60)
    if mins > 0:
        return f"{mins}m {secs}s"
    return f"{secs}s"


def evaluate_frame(frame: dict, history: list[dict]) -> dict:
    """Evaluate all deterministic security rules for one incoming frame.

    Args:
        frame: Normalized event dict with timestamp, location, object_type,
            object_id, description, plate, confidence.
        history: Previously stored frames ordered oldest-first (excluding `frame`).

    Returns:
        Dict describing whether an alert fired, the single merged severity,
        all triggered rules, all reasons, `why_fired`, `needs_review`,
        `is_known_van`, and `is_night`.
    """
    current_dt = parse_timestamp(frame["timestamp"])
    current_day = current_dt.date().isoformat()
    night = is_night_time(current_dt)

    location = _normalize_text(frame.get("location"))
    object_type = _normalize_text(frame.get("object_type"))
    object_id = str(frame.get("object_id") or "").strip()
    description = frame.get("description") or ""
    plate = frame.get("plate")
    confidence = float(frame.get("confidence", 1.0))

    hits: list[dict] = []
    known_van = False
    unverified_van = False
    visit_first_seen: str | None = None
    visit_frame_count: int = 1

    # Rule 1: Person at main gate between 22:00 and 05:00 -> HIGH
    if object_type == "person" and location == config.MAIN_GATE_ZONE and night:
        hits.append(
            {
                "rule": "night_gate_person",
                "severity": "HIGH",
                "reason": (
                    f"Person detected at {config.MAIN_GATE_ZONE} at "
                    f"{current_dt.strftime('%H:%M:%S')} (night hours 22:00-05:00)."
                ),
                "needs_review": False,
            }
        )

    # Rule 2: Same person in one zone for over 2 minutes (continuous sightings)
    # Consecutive sightings must be within LOITERING_MAX_GAP_SECONDS (60s).
    if object_type == "person" and object_id:
        prior_same_zone_dts = []
        for prev in reversed(history):
            prev_type = _normalize_text(prev.get("object_type"))
            prev_id = str(prev.get("object_id") or "").strip()
            prev_loc = _normalize_text(prev.get("location"))
            if prev_type == "person" and prev_id == object_id:
                prev_dt = parse_timestamp(prev["timestamp"])
                if prev_loc != location:
                    # Person moved to a different zone; continuous stay ended
                    break
                gap_ref = prior_same_zone_dts[-1] if prior_same_zone_dts else current_dt
                if (gap_ref - prev_dt).total_seconds() > config.LOITERING_MAX_GAP_SECONDS:
                    # Sighting gap too large — not continuous loitering
                    break
                prior_same_zone_dts.append(prev_dt)

        if prior_same_zone_dts:
            first_seen_dt = prior_same_zone_dts[-1]
            elapsed = (current_dt - first_seen_dt).total_seconds()
            if elapsed > config.LOITERING_SECONDS:
                visit_first_seen = first_seen_dt.strftime("%Y-%m-%d %H:%M:%S")
                visit_frame_count = len(prior_same_zone_dts) + 1
                loiter_sev = "HIGH" if night else "MEDIUM"
                period = "night hours (22:00-05:00)" if night else "daytime"
                hits.append(
                    {
                        "rule": "loitering",
                        "severity": loiter_sev,
                        "reason": (
                            f"Loitering: person '{object_id}' remained continuously in '{location}' "
                            f"for {_format_duration(elapsed)} (over 2m limit, max gap "
                            f"{config.LOITERING_MAX_GAP_SECONDS}s) during {period}."
                        ),
                        "needs_review": False,
                    }
                )

    # Rule 3 & 4: Vehicle rules (known delivery van vs unknown repeat vehicle)
    if object_type == "vehicle":
        known_van = is_known_delivery_van(plate, description)
        if known_van:
            if night:
                # Known van at night must still be flagged for human review
                hits.append(
                    {
                        "rule": "known_van_night_review",
                        "severity": "LOW",
                        "reason": (
                            f"Known delivery van (plate '{plate}', '{description}') "
                            f"arrived at {current_dt.strftime('%H:%M:%S')} during night hours "
                            f"(22:00-05:00) — flagged for human review."
                        ),
                        "needs_review": True,
                    }
                )
            # Known delivery van in daytime: log only (no alert from vehicle rule)
        else:
            unverified_van = is_unverified_branded_van(
                plate, description, frame.get("raw_text")
            )
            veh_key = get_vehicle_key(frame)
            same_day_sightings: list[tuple[datetime, str]] = []
            for prev in history:
                if _normalize_text(prev.get("object_type")) != "vehicle":
                    continue
                prev_dt = parse_timestamp(prev["timestamp"])
                if prev_dt.date().isoformat() != current_day:
                    continue
                if is_known_delivery_van(prev.get("plate"), prev.get("description")):
                    continue
                if get_vehicle_key(prev) == veh_key:
                    same_day_sightings.append(
                        (prev_dt, _normalize_text(prev.get("location")))
                    )

            # Group consecutive frames into distinct visits and record each visit time.
            visit_times: list[str] = []
            last_dt: datetime | None = None
            last_loc: str | None = None
            for s_dt, s_loc in same_day_sightings:
                if (
                    last_dt is None
                    or s_loc != last_loc
                    or (s_dt - last_dt).total_seconds() > config.VEHICLE_VISIT_GAP_SECONDS
                ):
                    visit_times.append(s_dt.strftime("%H:%M:%S"))
                last_dt = s_dt
                last_loc = s_loc

            is_new_visit = (
                last_dt is None
                or location != last_loc
                or (current_dt - last_dt).total_seconds() > config.VEHICLE_VISIT_GAP_SECONDS
            )
            if is_new_visit:
                visit_times.append(current_dt.strftime("%H:%M:%S"))

            visit_count = len(visit_times)
            if is_new_visit and visit_count >= config.REPEAT_UNKNOWN_VEHICLE_THRESHOLD:
                gap_min = config.VEHICLE_VISIT_GAP_SECONDS // 60
                veh_label = "Unverified vehicle" if unverified_van else "Unknown vehicle"
                times_str = ", ".join(visit_times)
                hits.append(
                    {
                        "rule": "repeat_unknown_vehicle",
                        "severity": "MEDIUM",
                        "reason": (
                            f"{veh_label} '{veh_key}' made {visit_count} distinct visits on "
                            f"{current_day} at {times_str} "
                            f"(threshold: {config.REPEAT_UNKNOWN_VEHICLE_THRESHOLD}+, "
                            f"new visit gap > {gap_min}m or zone change)."
                        ),
                        "needs_review": False,
                    }
                )

    # Rule 5: Low confidence -> mark "needs human review"
    if confidence < config.LOW_CONFIDENCE_THRESHOLD:
        pct = int(round(confidence * 100))
        thr_pct = int(round(config.LOW_CONFIDENCE_THRESHOLD * 100))
        hits.append(
            {
                "rule": "low_confidence_review",
                "severity": "LOW",
                "reason": (
                    f"Low detection confidence ({pct}% < {thr_pct}%) — needs human review."
                ),
                "needs_review": True,
            }
        )

    if not hits:
        return {
            "alert": False,
            "severity": None,
            "rules_triggered": [],
            "reasons": [],
            "why_fired": "",
            "needs_review": False,
            "is_known_van": known_van,
            "is_unverified_van": unverified_van,
            "is_night": night,
            "visit_first_seen": None,
            "visit_frame_count": 1,
        }

    # Combine all matching rules into ONE alert with the highest severity
    hits_sorted = sorted(
        hits,
        key=lambda h: config.SEVERITY_RANK[h["severity"]],
        reverse=True,
    )
    highest_severity = hits_sorted[0]["severity"]
    rules_triggered = [h["rule"] for h in hits_sorted]
    reasons = [h["reason"] for h in hits_sorted]
    needs_review = any(h["needs_review"] for h in hits_sorted)

    return {
        "alert": True,
        "severity": highest_severity,
        "rules_triggered": rules_triggered,
        "reasons": reasons,
        "why_fired": " | ".join(reasons),
        "needs_review": needs_review,
        "is_known_van": known_van,
        "is_unverified_van": unverified_van,
        "is_night": night,
        "visit_first_seen": visit_first_seen,
        "visit_frame_count": visit_frame_count,
    }
