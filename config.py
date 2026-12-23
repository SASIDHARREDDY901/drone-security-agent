"""Central configuration for the Drone Security Analyst Agent."""

from pathlib import Path

# Base paths
BASE_DIR = Path(__file__).resolve().parent
DB_PATH = BASE_DIR / "drone_security.db"

# LLM & Embedding configuration (API key lives in Streamlit secrets or env var)
GEMINI_MODEL = "gemini-3.8-flash"
GEMINI_FALLBACK_MODELS = [
    "gemini-3.5-flash",
    "gemini-3.5-flash-lite",
    "gemini-3.1-flash-lite",
]
GEMINI_EMBEDDING_MODEL = "gemini-embedding-001"

# Separate Chroma collections for Live (Gemini embeddings) and Demo (local fallback)
CHROMA_COLLECTION_LIVE = "drone_frames_live"
CHROMA_COLLECTION_DEMO = "drone_frames_demo"

# Time window defining night hours: 22:00 (inclusive) to 05:00 (exclusive)
NIGHT_START_HOUR = 22
NIGHT_END_HOUR = 5

# Alert rule thresholds
MAIN_GATE_ZONE = "main_gate"
LOITERING_SECONDS = 120  # Strictly over 2 minutes
LOITERING_MAX_GAP_SECONDS = 60  # Consecutive person sightings must be <= 60s apart
VEHICLE_VISIT_GAP_SECONDS = 900  # >15 min gap (or zone change) starts a new vehicle visit
REPEAT_UNKNOWN_VEHICLE_THRESHOLD = 3  # 3+ distinct visits in one calendar day
LOW_CONFIDENCE_THRESHOLD = 0.60

# Severity ranking (used when combining multiple rules on the same event)
SEVERITY_RANK = {
    "LOW": 1,
    "MEDIUM": 2,
    "HIGH": 3,
}

# Allowlist for known delivery vans.
# BOTH plate AND description must match (case-insensitive).
# A brand name alone (e.g., "FedEx van" with an unlisted plate) is NOT trusted.
KNOWN_DELIVERY_VANS = [
    {
        "plate": "DLV-4821",
        "description": "white Ford Transit delivery van",
        "label": "Regular Parcel Delivery",
    },
    {
        "plate": "UPS-1190",
        "description": "brown step van delivery truck",
        "label": "Scheduled Courier Van",
    },
]

# Valid alert statuses
ALERT_STATUSES = ("open", "confirmed", "dismissed")

# Friendly labels for the 3 built-in scenarios
SCENARIO_LABELS = {
    "normal_day": "Normal Day",
    "night_intruder": "Night Intruder",
    "repeat_unknown_vehicle": "Repeat Unknown Vehicle",
}
