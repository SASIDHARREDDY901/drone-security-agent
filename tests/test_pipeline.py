"""Pytest suite for Phase 1: data, SQLite database, deterministic rules, and search."""

from pathlib import Path

import db
import rules


def test_truck_logged_correctly(tmp_path: Path):
    """Blue Ford F150 in normal_day is logged with telemetry and raises no alert."""
    db_path = tmp_path / "test.db"
    db.rebuild_from_scenario("normal_day", db_path=db_path)

    matches = db.search_frames(query="Ford F150", db_path=db_path)
    assert len(matches) == 1
    truck = matches[0]
    assert truck["raw_text"] == "blue Ford F150 at main gate"
    assert truck["location"] == "main_gate"
    assert truck["altitude_m"] == 12.5
    assert truck["object_type"] == "vehicle"
    assert truck["timestamp"] == "2026-12-22 08:10:00"

    # Single daytime truck sighting should not raise an alert
    alerts = db.get_alerts(db_path=db_path)
    assert alerts == []


def test_midnight_alert_raised(tmp_path: Path):
    """Person at main gate between 22:00 and 05:00 raises a HIGH alert."""
    db_path = tmp_path / "test.db"
    db.init_db(db_path=db_path, rebuild=True)

    result = db.ingest_frame(
        {
            "timestamp": "2026-12-23 00:15:00",
            "location": "main_gate",
            "altitude_m": 9.0,
            "raw_text": "person at main gate at midnight",
            "object_type": "person",
            "object_id": "person_midnight",
            "description": "person in black jacket",
            "plate": None,
            "confidence": 0.91,
        },
        scenario="night_test",
        db_path=db_path,
    )
    assert result["decision"]["alert"] is True
    assert result["decision"]["severity"] == "HIGH"
    assert "night_gate_person" in result["decision"]["rules_triggered"]


def test_no_false_alert_for_daytime_delivery(tmp_path: Path):
    """Known delivery van (plate + description match) in daytime is log only."""
    db_path = tmp_path / "test.db"
    db.rebuild_from_scenario("normal_day", db_path=db_path)

    vans = db.search_frames(query="DLV-4821", db_path=db_path)
    assert len(vans) == 1
    assert vans[0]["is_known_van"] is True
    assert vans[0]["needs_review"] is False
    assert db.get_alerts(db_path=db_path) == []


def test_known_delivery_van_at_night_flagged_for_review(tmp_path: Path):
    """Even an allowlisted delivery van at night (22:00-05:00) is flagged for review."""
    db_path = tmp_path / "test.db"
    db.init_db(db_path=db_path, rebuild=True)

    result = db.ingest_frame(
        {
            "timestamp": "2026-12-23 01:20:00",
            "location": "driveway",
            "altitude_m": 9.5,
            "raw_text": "white Ford Transit delivery van at driveway, plate DLV-4821",
            "object_type": "vehicle",
            "object_id": "vehicle_dlv_4821",
            "description": "white Ford Transit delivery van",
            "plate": "DLV-4821",
            "confidence": 0.95,
        },
        scenario="night_van",
        db_path=db_path,
    )
    assert result["decision"]["is_known_van"] is True
    assert result["decision"]["needs_review"] is True
    assert result["decision"]["alert"] is True
    assert "known_van_night_review" in result["decision"]["rules_triggered"]


def test_brand_name_alone_not_trusted():
    """A brand name alone without matching allowlisted plate+description is NOT known."""
    assert rules.is_known_delivery_van("BAD-0001", "FedEx delivery van") is False
    assert rules.is_known_delivery_van("BAD-0001", "white Ford Transit delivery van") is False
    assert rules.is_known_delivery_van("DLV-4821", "FedEx van") is False
    assert rules.is_known_delivery_van("DLV-4821", "white Ford Transit delivery van") is True


def test_loitering_daytime_medium(tmp_path: Path):
    """Same person continuously in one zone for over 2 min during daytime raises MEDIUM."""
    db_path = tmp_path / "test.db"
    db.init_db(db_path=db_path, rebuild=True)

    # Continuous sightings (gaps <= 60s)
    for ts in (
        "2026-12-22 14:00:00",
        "2026-12-22 14:00:45",
        "2026-12-22 14:01:30",
        "2026-12-22 14:02:00",
    ):
        res = db.ingest_frame(
            {
                "timestamp": ts,
                "location": "driveway",
                "altitude_m": 10.0,
                "raw_text": f"person in driveway at {ts}",
                "object_type": "person",
                "object_id": "person_02",
                "description": "person in red cap",
                "plate": None,
                "confidence": 0.90,
            },
            scenario="loiter_day",
            db_path=db_path,
        )
        # Exactly 2 minutes (120s) is NOT over 2 minutes
        assert res["decision"]["alert"] is False

    # Over 2 minutes continuously -> MEDIUM loitering
    over_two_min = db.ingest_frame(
        {
            "timestamp": "2026-12-22 14:02:30",
            "location": "driveway",
            "altitude_m": 10.0,
            "raw_text": "person still in driveway at 2m 30s",
            "object_type": "person",
            "object_id": "person_02",
            "description": "person in red cap",
            "plate": None,
            "confidence": 0.90,
        },
        scenario="loiter_day",
        db_path=db_path,
    )
    assert over_two_min["decision"]["alert"] is True
    assert over_two_min["decision"]["severity"] == "MEDIUM"
    assert over_two_min["decision"]["rules_triggered"] == ["loitering"]


def test_loitering_night_high(tmp_path: Path):
    """Same person continuously in a non-gate zone for over 2 min at night raises HIGH."""
    db_path = tmp_path / "test.db"
    db.init_db(db_path=db_path, rebuild=True)

    for ts in (
        "2026-12-22 23:10:00",
        "2026-12-22 23:10:50",
        "2026-12-22 23:11:40",
    ):
        db.ingest_frame(
            {
                "timestamp": ts,
                "location": "back_patio",
                "altitude_m": 11.0,
                "raw_text": f"person on back patio at {ts}",
                "object_type": "person",
                "object_id": "person_night",
                "description": "person in dark coat",
                "plate": None,
                "confidence": 0.88,
            },
            scenario="loiter_night",
            db_path=db_path,
        )
    last = db.ingest_frame(
        {
            "timestamp": "2026-12-22 23:12:30",
            "location": "back_patio",
            "altitude_m": 11.0,
            "raw_text": "person still on back patio at 2m 30s",
            "object_type": "person",
            "object_id": "person_night",
            "description": "person in dark coat",
            "plate": None,
            "confidence": 0.88,
        },
        scenario="loiter_night",
        db_path=db_path,
    )
    assert last["decision"]["alert"] is True
    assert last["decision"]["severity"] == "HIGH"
    assert last["decision"]["rules_triggered"] == ["loitering"]


def test_combined_rules_single_alert_higher_severity_both_reasons(tmp_path: Path):
    """When two rules match the same event, raise ONE incident with max severity and both reasons."""
    db_path = tmp_path / "test.db"
    db.rebuild_from_scenario("night_intruder", db_path=db_path)

    # The night intruder at main_gate across 5 continuous frames is grouped into ONE HIGH incident
    incidents = db.get_alerts(db_path=db_path)
    gate_incidents = [a for a in incidents if a["location"] == "main_gate"]
    assert len(gate_incidents) == 1
    incident = gate_incidents[0]
    assert incident["severity"] == "HIGH"
    assert incident["first_seen"] == "2026-12-22 23:58:00"
    assert incident["last_seen"] == "2026-12-23 00:01:30"
    assert incident["duration_seconds"] == 210
    assert incident["frame_count"] == 5
    assert "night_gate_person" in incident["rules_triggered"]
    assert "loitering" in incident["rules_triggered"]
    assert len(incident["reasons"]) == 2
    assert "main_gate" in incident["why_fired"]
    assert "Loitering" in incident["why_fired"]


def test_repeat_unknown_vehicle_third_visit_medium(tmp_path: Path):
    """Unknown vehicle seen 3 times in a day raises MEDIUM on the 3rd sighting."""
    db_path = tmp_path / "test.db"
    db.rebuild_from_scenario("repeat_unknown_vehicle", db_path=db_path)

    veh_alerts = [
        a for a in db.get_alerts(db_path=db_path)
        if "repeat_unknown_vehicle" in a["rules_triggered"]
    ]
    assert len(veh_alerts) == 1
    assert veh_alerts[0]["severity"] == "MEDIUM"
    assert veh_alerts[0]["timestamp"] == "2026-12-22 15:20:00"
    assert "XYZ-9876" in veh_alerts[0]["why_fired"]


def test_low_confidence_marked_needs_review(tmp_path: Path):
    """Low confidence detection is flagged as needs_review."""
    db_path = tmp_path / "test.db"
    db.rebuild_from_scenario("night_intruder", db_path=db_path)

    blurry = db.search_frames(query="blurry", db_path=db_path)
    assert len(blurry) == 1
    assert blurry[0]["needs_review"] is True

    alerts = [a for a in db.get_alerts(db_path=db_path) if a["frame_id"] == blurry[0]["id"]]
    assert len(alerts) == 1
    assert alerts[0]["needs_review"] is True
    assert "low_confidence_review" in alerts[0]["rules_triggered"]


def test_search_by_object_and_time(tmp_path: Path):
    """Frame index supports searching by object/text, location, and time range."""
    db_path = tmp_path / "test.db"
    db.rebuild_from_scenario("normal_day", db_path=db_path)

    # Search by object text + time-of-day window
    morning_ford = db.search_frames(
        query="Ford",
        start_time="08:00",
        end_time="09:00",
        db_path=db_path,
    )
    assert len(morning_ford) == 1
    assert morning_ford[0]["plate"] == "TRK-2040"

    # Search by object type + location
    driveway_vehicles = db.search_frames(
        object_type="vehicle",
        location="driveway",
        db_path=db_path,
    )
    assert len(driveway_vehicles) == 1
    assert driveway_vehicles[0]["plate"] == "DLV-4821"

    # Search by generic word 'truck' finds the blue Ford F150 pickup truck
    trucks = db.search_frames(query="truck", db_path=db_path)
    assert len(trucks) == 1
    assert trucks[0]["plate"] == "TRK-2040"

    # Full ISO timestamp range with no match
    empty = db.search_frames(
        query="Ford",
        start_time="2026-12-22 18:00:00",
        end_time="2026-12-22 20:00:00",
        db_path=db_path,
    )
    assert empty == []


def test_alert_confirm_dismiss_and_db_rebuild(tmp_path: Path):
    """Confirm/Dismiss persists until rebuild; rebuild cleanly resets DB."""
    db_path = tmp_path / "test.db"
    db.rebuild_from_scenario("night_intruder", db_path=db_path)

    alerts = db.get_alerts(db_path=db_path)
    assert len(alerts) >= 1
    target_id = alerts[0]["id"]

    assert db.update_alert_status(target_id, "confirmed", db_path=db_path) is True
    confirmed = db.get_alerts(status="confirmed", db_path=db_path)
    assert len(confirmed) == 1
    assert confirmed[0]["id"] == target_id

    assert db.update_alert_status(target_id, "dismissed", db_path=db_path) is True
    assert db.get_alerts(status="dismissed", db_path=db_path)[0]["id"] == target_id

    # Rebuilding resets all alerts back to open
    db.rebuild_from_scenario("night_intruder", db_path=db_path)
    assert all(a["status"] == "open" for a in db.get_alerts(db_path=db_path))


def test_parked_unknown_car_three_frames_is_one_visit(tmp_path: Path):
    """A parked unknown car seen in 3 frames seconds apart counts as ONE visit, not 3."""
    db_path = tmp_path / "test.db"
    db.init_db(db_path=db_path, rebuild=True)

    for ts in ("2026-12-22 11:00:00", "2026-12-22 11:00:05", "2026-12-22 11:00:10"):
        res = db.ingest_frame(
            {
                "timestamp": ts,
                "location": "main_gate",
                "altitude_m": 12.0,
                "raw_text": "green Subaru parked at main gate, plate PRK-1111",
                "object_type": "vehicle",
                "object_id": "vehicle_prk1111",
                "description": "green Subaru",
                "plate": "PRK-1111",
                "confidence": 0.93,
            },
            scenario="parked_test",
            db_path=db_path,
        )
        assert res["decision"]["alert"] is False

    # Still only 1 visit even after 3 rapid frames
    assert db.get_alerts(db_path=db_path) == []

    # Returns after a long gap (> 15 min) -> visit 2 (still no alert)
    visit2 = db.ingest_frame(
        {
            "timestamp": "2026-12-22 11:30:00",
            "location": "main_gate",
            "altitude_m": 12.0,
            "raw_text": "green Subaru returned to main gate, plate PRK-1111",
            "object_type": "vehicle",
            "object_id": "vehicle_prk1111",
            "description": "green Subaru",
            "plate": "PRK-1111",
            "confidence": 0.93,
        },
        scenario="parked_test",
        db_path=db_path,
    )
    assert visit2["decision"]["alert"] is False

    # Returns after another long gap -> visit 3 -> MEDIUM alert
    visit3 = db.ingest_frame(
        {
            "timestamp": "2026-12-22 12:15:00",
            "location": "main_gate",
            "altitude_m": 12.0,
            "raw_text": "green Subaru returned a third time, plate PRK-1111",
            "object_type": "vehicle",
            "object_id": "vehicle_prk1111",
            "description": "green Subaru",
            "plate": "PRK-1111",
            "confidence": 0.93,
        },
        scenario="parked_test",
        db_path=db_path,
    )
    assert visit3["decision"]["alert"] is True
    assert visit3["decision"]["severity"] == "MEDIUM"
    assert "repeat_unknown_vehicle" in visit3["decision"]["rules_triggered"]


def test_person_large_gap_is_not_loitering(tmp_path: Path):
    """A person seen at 10:00 and again at 10:25 with nothing in between is NOT loitering."""
    db_path = tmp_path / "test.db"
    db.init_db(db_path=db_path, rebuild=True)

    first = db.ingest_frame(
        {
            "timestamp": "2026-12-22 10:00:00",
            "location": "driveway",
            "altitude_m": 10.0,
            "raw_text": "person walking in driveway",
            "object_type": "person",
            "object_id": "person_gap_test",
            "description": "person in blue shirt",
            "plate": None,
            "confidence": 0.90,
        },
        scenario="gap_test",
        db_path=db_path,
    )
    assert first["decision"]["alert"] is False

    second = db.ingest_frame(
        {
            "timestamp": "2026-12-22 10:25:00",
            "location": "driveway",
            "altitude_m": 10.0,
            "raw_text": "person seen again in driveway 25 min later",
            "object_type": "person",
            "object_id": "person_gap_test",
            "description": "person in blue shirt",
            "plate": None,
            "confidence": 0.90,
        },
        scenario="gap_test",
        db_path=db_path,
    )
    assert second["decision"]["alert"] is False
    assert db.get_alerts(db_path=db_path) == []


def test_night_person_gives_one_high_incident_not_five(tmp_path: Path):
    """5 continuous night-gate frames must produce ONE HIGH incident with timing & frame_count."""
    db_path = tmp_path / "test.db"
    db.rebuild_from_scenario("night_intruder", db_path=db_path)

    gate_incidents = [a for a in db.get_alerts(db_path=db_path) if a["location"] == "main_gate"]
    assert len(gate_incidents) == 1
    inc = gate_incidents[0]
    assert inc["severity"] == "HIGH"
    assert inc["first_seen"] == "2026-12-22 23:58:00"
    assert inc["last_seen"] == "2026-12-23 00:01:30"
    assert inc["duration_seconds"] == 210
    assert inc["frame_count"] == 5

    # Total incidents in night_intruder: 1 gate HIGH + 1 night van LOW + 1 blurry LOW = 3
    all_incidents = db.get_alerts(db_path=db_path)
    assert len(all_incidents) == 3


def test_confirmed_or_dismissed_incident_stays_unless_severity_rises(tmp_path: Path):
    """Confirmed/dismissed incident stays so on same severity, but reopens if severity rises."""
    db_path = tmp_path / "test.db"
    db.init_db(db_path=db_path, rebuild=True)

    # Frame 1: low confidence person in back_patio at daytime -> LOW incident
    r1 = db.ingest_frame(
        {
            "timestamp": "2026-12-22 14:00:00",
            "location": "back_patio",
            "altitude_m": 10.0,
            "raw_text": "blurry person on back patio",
            "object_type": "person",
            "object_id": "person_status_test",
            "description": "person in grey coat",
            "plate": None,
            "confidence": 0.45,
        },
        scenario="status_test",
        db_path=db_path,
    )
    inc_id = r1["alert_id"]
    assert inc_id is not None
    assert db.get_alerts(db_path=db_path)[0]["severity"] == "LOW"

    # Operator confirms it
    assert db.update_alert_status(inc_id, "confirmed", db_path=db_path) is True

    # Frame 2 (45s later): still LOW -> stays confirmed, frame_count increments to 2
    r2 = db.ingest_frame(
        {
            "timestamp": "2026-12-22 14:00:45",
            "location": "back_patio",
            "altitude_m": 10.0,
            "raw_text": "blurry person still on back patio",
            "object_type": "person",
            "object_id": "person_status_test",
            "description": "person in grey coat",
            "plate": None,
            "confidence": 0.45,
        },
        scenario="status_test",
        db_path=db_path,
    )
    assert r2["alert_id"] == inc_id
    inc = db.get_alerts(db_path=db_path)[0]
    assert inc["status"] == "confirmed"
    assert inc["severity"] == "LOW"
    assert inc["frame_count"] == 2

    # Frame 3 (90s) -> still LOW, dismissed test
    assert db.update_alert_status(inc_id, "dismissed", db_path=db_path) is True
    db.ingest_frame(
        {
            "timestamp": "2026-12-22 14:01:30",
            "location": "back_patio",
            "altitude_m": 10.0,
            "raw_text": "blurry person on back patio at 90s",
            "object_type": "person",
            "object_id": "person_status_test",
            "description": "person in grey coat",
            "plate": None,
            "confidence": 0.45,
        },
        scenario="status_test",
        db_path=db_path,
    )
    assert db.get_alerts(db_path=db_path)[0]["status"] == "dismissed"

    # Frame 4 (135s > 120s): loitering triggers MEDIUM > LOW -> severity rises -> reopens!
    r4 = db.ingest_frame(
        {
            "timestamp": "2026-12-22 14:02:15",
            "location": "back_patio",
            "altitude_m": 10.0,
            "raw_text": "blurry person still on back patio past 2 min",
            "object_type": "person",
            "object_id": "person_status_test",
            "description": "person in grey coat",
            "plate": None,
            "confidence": 0.45,
        },
        scenario="status_test",
        db_path=db_path,
    )
    assert r4["alert_id"] == inc_id
    escalated = db.get_alerts(db_path=db_path)[0]
    assert escalated["severity"] == "MEDIUM"
    assert escalated["status"] == "open"
    assert escalated["frame_count"] == 4
    assert "low_confidence_review" in escalated["rules_triggered"]
    assert "loitering" in escalated["rules_triggered"]


def test_multi_rule_explanation_and_action_cover_all_rules():
    """Demo explanation & recommended action must cover EVERY triggered rule."""
    import scenarios

    exp, action = scenarios.get_demo_explanation(["night_gate_person", "loitering"])
    assert "22:00-05:00" in exp or "quiet night hours" in exp.lower()
    assert "2 minutes" in exp.lower()
    assert "gate" in action.lower()
    assert "monitoring" in action.lower() or "verify" in action.lower()


def test_app_has_no_phase_text():
    """UI screen must not display 'Phase' wording or leftover debug text."""
    app_src = Path("app.py").read_text(encoding="utf-8")
    assert "phase " not in app_src.lower()
    assert "todo" not in app_src.lower()
    assert "fixme" not in app_src.lower()


def test_image_upload_good_bad_and_failed_api(tmp_path: Path, monkeypatch):
    """Image upload handles a valid PNG, rejects corrupt bytes, and falls back on API failure."""
    import io
    from PIL import Image
    import llm

    # Good image bytes
    buf = io.BytesIO()
    Image.new("RGB", (64, 64), color=(120, 120, 120)).save(buf, format="PNG")
    good_bytes = buf.getvalue()

    ok, err = llm.validate_image_bytes(good_bytes)
    assert ok is True
    assert err is None

    # Bad / corrupted bytes
    bad_ok, bad_err = llm.validate_image_bytes(b"not-a-real-image-file")
    assert bad_ok is False
    assert bad_err is not None
    bad_res = llm.describe_uploaded_image(
        image_bytes=b"not-a-real-image-file",
        mime_type="image/jpeg",
        location="main_gate",
        timestamp="2026-12-23 12:00:00",
        altitude_m=10.0,
        image_name="fake.jpg",
        use_live=False,
    )
    assert bad_res["frame"] is None
    assert bad_res["error"] is not None

    # Failed live API call -> clearly labelled Demo fallback
    def _boom(api_key):
        raise RuntimeError("simulated 503 outage")

    monkeypatch.setattr(llm, "_get_client", _boom)
    fail_res = llm.describe_uploaded_image(
        image_bytes=good_bytes,
        mime_type="image/png",
        location="main_gate",
        timestamp="2026-12-23 12:00:00",
        altitude_m=10.0,
        image_name="gate.png",
        use_live=True,
        api_key="dummy-key",
    )
    assert fail_res["source"] == "demo"
    assert fail_res["model_used"] == "demo"
    assert "503" in (fail_res["fallback_reason"] or "")
    assert fail_res["frame"]["confidence"] < 0.60


def test_live_fallback_chain_reports_model_used(monkeypatch):
    """When primary model fails with 503, fallback model answers and its name is reported."""
    import llm

    class _FakeResp:
        def __init__(self, text):
            self.text = text

    class _FakeModels:
        def generate_content(self, model, contents):
            if model == "gemini-3.8-flash":
                raise RuntimeError("503 UNAVAILABLE")
            if model == "gemini-3.5-flash":
                return _FakeResp('{"explanation": "Covers both rules.", "recommended_action": "Check gate and keep watching."}')
            raise AssertionError(f"Unexpected model {model}")

    class _FakeClient:
        models = _FakeModels()

    monkeypatch.setattr(llm, "_get_client", lambda key: _FakeClient())
    res = llm.generate_alert_explanation(
        {
            "severity": "HIGH",
            "location": "main_gate",
            "first_seen": "2026-12-22 23:58:00",
            "last_seen": "2026-12-23 00:01:30",
            "frame_count": 5,
            "rules_triggered": ["night_gate_person", "loitering"],
            "reasons": ["Person at main gate", "Loitering over 2m"],
        },
        use_live=True,
        api_key="dummy-key",
    )
    assert res["source"] == "live"
    assert res["model_used"] == "gemini-3.5-flash"
    assert "gemini-3.8-flash" in (res["fallback_reason"] or "")


def test_loitering_incident_starts_at_first_continuous_sighting(tmp_path: Path):
    """Loitering incident starts at 14:00:00 (3m, 5 frames), not when threshold is crossed."""
    db_path = tmp_path / "loiter_start.db"
    db.rebuild_from_scenario("repeat_unknown_vehicle", db_path=db_path)

    loiter_incs = [
        a for a in db.get_alerts(db_path=db_path)
        if "loitering" in a["rules_triggered"]
    ]
    assert len(loiter_incs) == 1
    inc = loiter_incs[0]
    assert inc["first_seen"] == "2026-12-22 14:00:00"
    assert inc["last_seen"] == "2026-12-22 14:03:00"
    assert inc["duration_seconds"] == 180
    assert inc["frame_count"] == 5


def test_repeat_vehicle_incident_shows_all_three_visits_and_times(tmp_path: Path):
    """Repeat unknown vehicle incident lists all 3 visit timestamps in its reason."""
    db_path = tmp_path / "repeat_times.db"
    db.rebuild_from_scenario("repeat_unknown_vehicle", db_path=db_path)

    veh_incs = [
        a for a in db.get_alerts(db_path=db_path)
        if "repeat_unknown_vehicle" in a["rules_triggered"]
    ]
    assert len(veh_incs) == 1
    why = veh_incs[0]["why_fired"]
    assert "09:05:00" in why
    assert "11:40:00" in why
    assert "15:20:00" in why


def test_actions_only_human_review_no_tactical_words():
    """Actions must only suggest review/verify/check logs — no intercept, spotlight, or audio."""
    import scenarios

    forbidden = ("intercept", "confront", "spotlight", "siren", "audio warning", "alarm")
    for rule_name, (exp, action) in scenarios.DEMO_ALERT_EXPLANATIONS.items():
        act_low = action.lower()
        for word in forbidden:
            assert word not in act_low, f"Forbidden word '{word}' found in {rule_name} action: {action}"

    llm_src = Path("llm.py").read_text(encoding="utf-8").lower()
    assert "review footage" in llm_src
    assert "verify identity" in llm_src
    assert "check logs" in llm_src


def test_event_logs_label_rule_entries_as_rules(tmp_path: Path):
    """Event log rows must be labeled mode='rules', never 'demo'."""
    db_path = tmp_path / "logs_mode.db"
    db.rebuild_from_scenario("night_intruder", db_path=db_path)

    logs = db.get_event_logs(db_path=db_path)
    assert len(logs) > 0
    assert all(log["mode"] == "rules" for log in logs)


def test_upload_image_updates_frame_count_and_search_immediately():
    """app.py must persist last upload result and call st.rerun() so counts/search refresh at once."""
    app_src = Path("app.py").read_text(encoding="utf-8")
    upload_section = app_src.split("# --- Image Upload Tab ---", 1)[1].split("# --- Chat Tab ---", 1)[0]
    assert "st.rerun()" in upload_section
    assert "last_upload_result" in upload_section


def test_no_raw_api_error_text_rendered_on_screen():
    """Screens must never display raw API fallback_reason / error text to users."""
    app_src = Path("app.py").read_text(encoding="utf-8")
    assert "{fallback_note}" not in app_src
    assert 'res["fallback_reason"]' not in app_src
    assert 'ans["fallback_reason"]' not in app_src


def test_unlisted_fedex_van_labeled_unverified(tmp_path: Path):
    """A delivery van with a FedEx logo but unlisted plate must be explicitly labeled 'unverified'."""
    db_path = tmp_path / "unverified_van.db"
    db.rebuild_from_scenario("repeat_unknown_vehicle", db_path=db_path)

    fedex_frames = db.search_frames(query="BAD-0001", db_path=db_path)
    assert len(fedex_frames) == 1
    assert fedex_frames[0]["is_known_van"] is False

    logs = [
        log for log in db.get_event_logs(db_path=db_path)
        if log["frame_id"] == fedex_frames[0]["id"]
    ]
    assert len(logs) == 1
    assert "unverified" in logs[0]["message"].lower()

    # Also verify rules.evaluate_frame tags it unverified
    decision = rules.evaluate_frame(
        {
            "timestamp": "2026-12-22 16:45:00",
            "location": "main_gate",
            "altitude_m": 11.0,
            "raw_text": "white Ford Transit delivery van with FedEx logo, plate BAD-0001",
            "object_type": "vehicle",
            "object_id": "vehicle_fake_fedex",
            "description": "white Ford Transit delivery van FedEx",
            "plate": "BAD-0001",
            "confidence": 0.90,
        },
        history=[],
    )
    assert decision["is_known_van"] is False
    assert decision["is_unverified_van"] is True


def test_chat_general_questions_return_all_scenario_frames(tmp_path: Path):
    """General questions (what objects, what happened, summarise, how many) use ALL frames."""
    import agent

    db_path = tmp_path / "chat_general.db"
    db.rebuild_from_scenario("normal_day", db_path=db_path)
    total_frames = len(db.get_frames(db_path=db_path, scenario="normal_day"))
    assert total_frames == 4

    for q in (
        "What objects were seen?",
        "What happened?",
        "Summarise the events",
        "How many vehicles were seen?",
        "How many people were seen?",
    ):
        res = agent.ask_stored_events(
            question=q,
            scenario="normal_day",
            db_path=db_path,
            use_live=False,
        )
        assert len(res["matched_frames"]) >= 1, f"Expected matches for '{q}', got 0"
        if "vehicles" in q.lower():
            assert all(f["object_type"] == "vehicle" for f in res["matched_frames"])
            assert len(res["matched_frames"]) == 3
        elif "people" in q.lower():
            assert all(f["object_type"] == "person" for f in res["matched_frames"])
            assert len(res["matched_frames"]) == 1
        else:
            assert len(res["matched_frames"]) == total_frames


def test_chat_truck_matches_f150_and_pickup_and_missing_dog_says_no_record(tmp_path: Path):
    """'truck' matches F150 / F-150 / pickup even without the word 'truck'; 'dog' says no record."""
    import agent

    db_path = tmp_path / "chat_truck.db"
    db.init_db(db_path=db_path, rebuild=True)

    # Frame with 'Ford F-150' and NO word 'truck'
    db.ingest_frame(
        {
            "timestamp": "2026-12-22 09:00:00",
            "location": "main_gate",
            "altitude_m": 11.0,
            "raw_text": "blue Ford F-150 at main gate",
            "object_type": "vehicle",
            "object_id": "veh_f150",
            "description": "blue Ford F-150",
            "plate": None,
            "confidence": 0.95,
        },
        scenario="syn_test",
        db_path=db_path,
    )
    # Frame with 'pickup' and NO word 'truck'
    db.ingest_frame(
        {
            "timestamp": "2026-12-22 14:30:00",
            "location": "driveway",
            "altitude_m": 10.0,
            "raw_text": "red pickup at driveway",
            "object_type": "vehicle",
            "object_id": "veh_pickup",
            "description": "red pickup",
            "plate": None,
            "confidence": 0.92,
        },
        scenario="syn_test",
        db_path=db_path,
    )

    truck_res = agent.ask_stored_events(
        question="Was there a truck?",
        scenario="syn_test",
        db_path=db_path,
        use_live=False,
    )
    assert len(truck_res["matched_frames"]) == 2

    # Specific location + time question
    loc_res = agent.ask_stored_events(
        question="Anything at driveway in the afternoon?",
        scenario="syn_test",
        db_path=db_path,
        use_live=False,
    )
    assert len(loc_res["matched_frames"]) == 1
    assert loc_res["matched_frames"][0]["location"] == "driveway"

    # Nothing matches 'dog'
    dog_res = agent.ask_stored_events(
        question="Was there a dog?",
        scenario="syn_test",
        db_path=db_path,
        use_live=False,
    )
    assert dog_res["matched_frames"] == []
    assert dog_res["matched_incidents"] == []
    assert "no" in dog_res["answer"].lower() or "don't have" in dog_res["answer"].lower()


def test_chat_live_words_from_retrieved_records_with_plain_fallback(tmp_path: Path, monkeypatch):
    """Chat uses live model on retrieved records only, and falls back to a plain list if live fails."""
    import agent
    import llm

    db_path = tmp_path / "chat_live.db"
    db.rebuild_from_scenario("normal_day", db_path=db_path)

    captured = {}

    class _FakeResp:
        text = "Three vehicles (blue Ford F150, known delivery van, silver sedan) and one person were seen."

    class _FakeModels:
        def generate_content(self, model, contents):
            captured["prompt"] = contents
            return _FakeResp()

    class _FakeClient:
        models = _FakeModels()

    monkeypatch.setattr(llm, "_get_client", lambda key: _FakeClient())
    live_res = agent.ask_stored_events(
        question="What objects were seen?",
        scenario="normal_day",
        db_path=db_path,
        use_live=True,
        api_key="dummy-key",
    )
    assert live_res["source"] == "live"
    assert "Ford F150" in captured["prompt"]
    assert "silver sedan" in captured["prompt"]

    # If live fails -> plain fallback list of retrieved records
    monkeypatch.setattr(llm, "_get_client", lambda key: (_ for _ in ()).throw(RuntimeError("503")))
    fb_res = agent.ask_stored_events(
        question="What objects were seen?",
        scenario="normal_day",
        db_path=db_path,
        use_live=True,
        api_key="dummy-key",
    )
    assert fb_res["source"] == "demo"
    assert "Ford F150" in fb_res["answer"]
    assert "silver sedan" in fb_res["answer"]


def test_event_logs_default_mode_is_rules_even_on_legacy_db(tmp_path: Path):
    """Legacy DB rows labeled 'demo' are normalized to 'rules' on init_db and rebuild."""
    import sqlite3

    db_path = tmp_path / "legacy.db"
    db.rebuild_from_scenario("normal_day", db_path=db_path)

    # Simulate an older DB where event_logs.mode had 'demo'
    with sqlite3.connect(db_path) as conn:
        conn.execute("UPDATE event_logs SET mode = 'demo'")

    db.init_db(db_path=db_path, rebuild=False)
    logs = db.get_event_logs(db_path=db_path)
    assert logs and all(log["mode"] == "rules" for log in logs)

    db.rebuild_from_scenario("repeat_unknown_vehicle", db_path=db_path)
    rebuilt_logs = db.get_event_logs(db_path=db_path)
    assert rebuilt_logs and all(log["mode"] == "rules" for log in rebuilt_logs)




def test_langgraph_pipeline_and_grounded_chat_no_data(tmp_path: Path):
    """LangGraph flow runs perceive->remember->decide->act and chat says when no data matches."""
    import agent
    import memory

    db_path = tmp_path / "agent.db"
    db.rebuild_from_scenario("normal_day", db_path=db_path)
    memory.rebuild_memory(db.get_frames(db_path=db_path), mode="demo", api_key=None)

    res = agent.run_frame_pipeline(
        raw_frame={
            "timestamp": "2026-12-23 00:10:00",
            "location": "main_gate",
            "altitude_m": 9.0,
            "raw_text": "person standing at main gate after midnight",
            "object_type": "person",
            "object_id": "person_graph_01",
            "description": "person in black hoodie",
            "plate": None,
            "confidence": 0.92,
        },
        scenario="normal_day",
        db_path=db_path,
        use_live=False,
    )
    assert res["decision"]["alert"] is True
    assert res["decision"]["severity"] == "HIGH"
    assert res["alert_id"] is not None
    assert res["llm_source"] == "demo"

    # Question matching stored data returns factual match
    hit = agent.ask_stored_events(
        question="Was there a Ford F150?",
        scenario="normal_day",
        db_path=db_path,
        use_live=False,
    )
    assert "Ford F150" in hit["answer"]
    assert any("Ford F150" in f["raw_text"] for f in hit["matched_frames"])

    exact_f150 = agent.ask_stored_events(
        question="Was there an F150?",
        scenario="normal_day",
        db_path=db_path,
        use_live=False,
    )
    assert len(exact_f150["matched_frames"]) == 1

    # Question with NO matching stored data explicitly says so
    miss = agent.ask_stored_events(
        question="Was there a red helicopter on the roof?",
        scenario="normal_day",
        db_path=db_path,
        use_live=False,
    )
    assert "don't have any stored events" in miss["answer"].lower()
    assert miss["matched_frames"] == []
    assert miss["matched_incidents"] == []



