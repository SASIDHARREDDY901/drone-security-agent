"""Simulated drone scenarios and clearly labeled Demo-mode saved outputs."""

SCENARIOS = {
    "normal_day": [
        {
            "timestamp": "2026-12-22 08:10:00",
            "location": "main_gate",
            "altitude_m": 12.5,
            "raw_text": "blue Ford F150 at main gate",
            "object_type": "vehicle",
            "object_id": "vehicle_ford_f150",
            "description": "blue Ford F150 pickup truck",
            "plate": "TRK-2040",
            "confidence": 0.94,
            "source": "simulated",
            "mode": "demo",
        },
        {
            "timestamp": "2026-12-22 10:30:00",
            "location": "driveway",
            "altitude_m": 10.0,
            "raw_text": "white Ford Transit delivery van at driveway, plate DLV-4821",
            "object_type": "vehicle",
            "object_id": "vehicle_dlv_4821",
            "description": "white Ford Transit delivery van",
            "plate": "DLV-4821",
            "confidence": 0.96,
            "source": "simulated",
            "mode": "demo",
        },
        {
            "timestamp": "2026-12-22 13:15:00",
            "location": "back_patio",
            "altitude_m": 15.0,
            "raw_text": "person checking garden hose on back patio",
            "object_type": "person",
            "object_id": "person_resident_01",
            "description": "person in green jacket",
            "plate": None,
            "confidence": 0.89,
            "source": "simulated",
            "mode": "demo",
        },
        {
            "timestamp": "2026-12-22 16:05:00",
            "location": "main_gate",
            "altitude_m": 11.0,
            "raw_text": "silver sedan passing main gate",
            "object_type": "vehicle",
            "object_id": "vehicle_silver_sedan",
            "description": "silver sedan",
            "plate": "PAS-3312",
            "confidence": 0.91,
            "source": "simulated",
            "mode": "demo",
        },
    ],
    "night_intruder": [
        {
            "timestamp": "2026-12-22 23:58:00",
            "location": "main_gate",
            "altitude_m": 8.5,
            "raw_text": "unknown person standing at main gate in dark hoodie",
            "object_type": "person",
            "object_id": "person_intruder_01",
            "description": "person in dark hoodie",
            "plate": None,
            "confidence": 0.88,
            "source": "simulated",
            "mode": "demo",
        },
        {
            "timestamp": "2026-12-22 23:58:50",
            "location": "main_gate",
            "altitude_m": 8.5,
            "raw_text": "same person in dark hoodie lingering at main gate",
            "object_type": "person",
            "object_id": "person_intruder_01",
            "description": "person in dark hoodie",
            "plate": None,
            "confidence": 0.89,
            "source": "simulated",
            "mode": "demo",
        },
        {
            "timestamp": "2026-12-22 23:59:40",
            "location": "main_gate",
            "altitude_m": 8.2,
            "raw_text": "same person in dark hoodie inspecting main gate keypad",
            "object_type": "person",
            "object_id": "person_intruder_01",
            "description": "person in dark hoodie",
            "plate": None,
            "confidence": 0.90,
            "source": "simulated",
            "mode": "demo",
        },
        {
            "timestamp": "2026-12-23 00:00:35",
            "location": "main_gate",
            "altitude_m": 8.0,
            "raw_text": "same person in dark hoodie checking main gate lock",
            "object_type": "person",
            "object_id": "person_intruder_01",
            "description": "person in dark hoodie",
            "plate": None,
            "confidence": 0.90,
            "source": "simulated",
            "mode": "demo",
        },
        {
            "timestamp": "2026-12-23 00:01:30",
            "location": "main_gate",
            "altitude_m": 8.0,
            "raw_text": "same person in dark hoodie still at main gate near lock",
            "object_type": "person",
            "object_id": "person_intruder_01",
            "description": "person in dark hoodie",
            "plate": None,
            "confidence": 0.90,
            "source": "simulated",
            "mode": "demo",
        },
        {
            "timestamp": "2026-12-23 01:20:00",
            "location": "driveway",
            "altitude_m": 9.5,
            "raw_text": "white Ford Transit delivery van at driveway at night, plate DLV-4821",
            "object_type": "vehicle",
            "object_id": "vehicle_dlv_4821",
            "description": "white Ford Transit delivery van",
            "plate": "DLV-4821",
            "confidence": 0.92,
            "source": "simulated",
            "mode": "demo",
        },
        {
            "timestamp": "2026-12-23 02:40:00",
            "location": "side_yard",
            "altitude_m": 14.0,
            "raw_text": "blurry moving shape near side yard fence",
            "object_type": "unknown",
            "object_id": "unknown_shadow_01",
            "description": "blurry silhouette near fence",
            "plate": None,
            "confidence": 0.42,
            "source": "simulated",
            "mode": "demo",
        },
    ],
    "repeat_unknown_vehicle": [
        {
            "timestamp": "2026-12-22 09:05:00",
            "location": "main_gate",
            "altitude_m": 12.0,
            "raw_text": "silver Honda Civic slowly passing main gate, plate XYZ-9876",
            "object_type": "vehicle",
            "object_id": "vehicle_civic_xyz",
            "description": "silver Honda Civic",
            "plate": "XYZ-9876",
            "confidence": 0.93,
            "source": "simulated",
            "mode": "demo",
        },
        {
            "timestamp": "2026-12-22 11:40:00",
            "location": "main_gate",
            "altitude_m": 11.5,
            "raw_text": "silver Honda Civic parked briefly near main gate, plate XYZ-9876",
            "object_type": "vehicle",
            "object_id": "vehicle_civic_xyz",
            "description": "silver Honda Civic",
            "plate": "XYZ-9876",
            "confidence": 0.92,
            "source": "simulated",
            "mode": "demo",
        },
        {
            "timestamp": "2026-12-22 14:00:00",
            "location": "driveway",
            "altitude_m": 10.5,
            "raw_text": "person in red cap standing in driveway",
            "object_type": "person",
            "object_id": "person_loiter_02",
            "description": "person in red cap",
            "plate": None,
            "confidence": 0.87,
            "source": "simulated",
            "mode": "demo",
        },
        {
            "timestamp": "2026-12-22 14:00:50",
            "location": "driveway",
            "altitude_m": 10.5,
            "raw_text": "person in red cap pacing in driveway",
            "object_type": "person",
            "object_id": "person_loiter_02",
            "description": "person in red cap",
            "plate": None,
            "confidence": 0.88,
            "source": "simulated",
            "mode": "demo",
        },
        {
            "timestamp": "2026-12-22 14:01:40",
            "location": "driveway",
            "altitude_m": 10.5,
            "raw_text": "person in red cap looking toward garage in driveway",
            "object_type": "person",
            "object_id": "person_loiter_02",
            "description": "person in red cap",
            "plate": None,
            "confidence": 0.88,
            "source": "simulated",
            "mode": "demo",
        },
        {
            "timestamp": "2026-12-22 14:02:20",
            "location": "driveway",
            "altitude_m": 10.5,
            "raw_text": "person in red cap still waiting in driveway",
            "object_type": "person",
            "object_id": "person_loiter_02",
            "description": "person in red cap",
            "plate": None,
            "confidence": 0.88,
            "source": "simulated",
            "mode": "demo",
        },
        {
            "timestamp": "2026-12-22 14:03:00",
            "location": "driveway",
            "altitude_m": 10.5,
            "raw_text": "person in red cap still standing in driveway",
            "object_type": "person",
            "object_id": "person_loiter_02",
            "description": "person in red cap",
            "plate": None,
            "confidence": 0.88,
            "source": "simulated",
            "mode": "demo",
        },
        {
            "timestamp": "2026-12-22 15:20:00",
            "location": "main_gate",
            "altitude_m": 12.0,
            "raw_text": "silver Honda Civic returns to main gate a third time, plate XYZ-9876",
            "object_type": "vehicle",
            "object_id": "vehicle_civic_xyz",
            "description": "silver Honda Civic",
            "plate": "XYZ-9876",
            "confidence": 0.95,
            "source": "simulated",
            "mode": "demo",
        },
        {
            "timestamp": "2026-12-22 16:45:00",
            "location": "main_gate",
            "altitude_m": 11.0,
            "raw_text": "white Ford Transit delivery van with FedEx sticker, unlisted plate BAD-0001",
            "object_type": "vehicle",
            "object_id": "vehicle_fake_fedex",
            "description": "white Ford Transit delivery van FedEx",
            "plate": "BAD-0001",
            "confidence": 0.90,
            "source": "simulated",
            "mode": "demo",
        },
    ],
}

# Saved Demo-mode summaries (always tagged as demo — never presented as live LLM output)
DEMO_SCENARIO_SUMMARIES = {
    "normal_day": (
        "[DEMO] Quiet daytime on the property: a blue Ford F150 passed the main gate, "
        "a known delivery van completed a daytime drop-off, and no alerts fired."
    ),
    "night_intruder": (
        "[DEMO] Active night event: an unidentified person loitered at the main gate past midnight, "
        "a known delivery van arrived during night hours for review, and one blurry shape needs human review."
    ),
    "repeat_unknown_vehicle": (
        "[DEMO] Repeated activity detected: an unknown silver Honda Civic visited the main gate 3 times "
        "and a person loitered in the driveway for 3 minutes during the afternoon."
    ),
}

# Saved Demo-mode explanations keyed by primary rule name
DEMO_ALERT_EXPLANATIONS = {
    "night_gate_person": (
        "[DEMO] A person was spotted at the main gate during quiet night hours (22:00-05:00), "
        "when normal visitor traffic is not expected.",
        "Review the clip immediately, verify the gate is locked, and contact security or local authorities if unrecognized.",
    ),
    "loitering": (
        "[DEMO] The same person stayed in one zone for longer than 2 minutes, which can indicate "
        "scouting or waiting near an entry point.",
        "Keep monitoring the zone and verify whether the person is an expected visitor or contractor.",
    ),
    "repeat_unknown_vehicle": (
        "[DEMO] An unlisted vehicle was observed 3 or more times on the same day, which may "
        "indicate casing or repeated unauthorized visits.",
        "Save the license plate and timestamps, check entry logs, and continue watching for another pass.",
    ),
    "known_van_night_review": (
        "[DEMO] Even though this delivery van matches the allowlist, arriving during night hours "
        "(22:00-05:00) is unusual and should be double-checked by a person.",
        "Confirm whether an overnight delivery was scheduled and check the driver/drop-off footage.",
    ),
    "low_confidence_review": (
        "[DEMO] The detection confidence fell below the safety threshold, so the system cannot "
        "reliably classify what it saw.",
        "Inspect the captured frame manually to dismiss a false alarm or escalate if it looks suspicious.",
    ),
}


def get_scenario_frames(scenario_name: str) -> list[dict]:
    """Return a fresh copy of the simulated frames for the named scenario."""
    if scenario_name not in SCENARIOS:
        raise ValueError(
            f"Unknown scenario '{scenario_name}'. Expected one of: {list(SCENARIOS.keys())}"
        )
    return [dict(frame) for frame in SCENARIOS[scenario_name]]


def get_demo_explanation(rules_triggered: list[str]) -> tuple[str, str]:
    """Return a saved (explanation, recommended_action) pair covering ALL matched rules."""
    if not rules_triggered:
        return ("", "")

    explanations: list[str] = []
    actions: list[str] = []
    seen: set[str] = set()

    for rule_name in rules_triggered:
        if rule_name in seen:
            continue
        seen.add(rule_name)
        if rule_name in DEMO_ALERT_EXPLANATIONS:
            exp, act = DEMO_ALERT_EXPLANATIONS[rule_name]
            # Strip repeated [DEMO] prefix on individual pieces; add once at the start
            exp_clean = exp.removeprefix("[DEMO] ").strip()
            explanations.append(exp_clean)
            actions.append(act.strip())
        else:
            explanations.append(f"Deterministic rule '{rule_name}' matched this event.")
            actions.append("Review the recorded frame and confirm or dismiss the incident.")

    combined_exp = "[DEMO] " + " ".join(explanations)
    combined_act = " ".join(dict.fromkeys(actions))
    return (combined_exp, combined_act)
