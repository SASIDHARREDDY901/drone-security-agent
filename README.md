# Drone Security Analyst Agent (Prototype)

A deterministic-first security analyst agent for a docked property drone.
Rules run in Python code (`rules.py`) — Gemini only describes images, explains
incidents, summarizes events, and answers questions grounded in stored records.

## Flow

`perceive -> remember -> decide -> act` (built with LangGraph)

- **SQLite (`db.py`):** stores frames, event logs, and grouped incidents
- **Chroma (`memory.py`):** separate `drone_frames_live` (Gemini embeddings) and
  `drone_frames_demo` (lightweight local fallback) collections
- **Rules (`rules.py`):** deterministic night gate, continuous loitering, repeat
  unknown vehicle visits, known delivery van allowlist, low confidence review
- **LLM (`llm.py`):** `gemini-3.8-flash` via `google-genai` with clearly labeled
  Demo fallback if no key is set or an API call fails

## Quick Start (Local, Python 3.12)

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pytest -v
.\.venv\Scripts\streamlit.exe run app.py
```

To enable Live Gemini mode locally, copy `.streamlit/secrets.toml.example` to
`.streamlit/secrets.toml` and set `GEMINI_API_KEY`.

## Deploy on Streamlit Community Cloud

1. Push this repo to GitHub (`.streamlit/secrets.toml` is ignored by `.gitignore`).
2. Deploy `app.py` on [share.streamlit.io](https://share.streamlit.io/) with Python `3.12`.
3. Under **Settings -> Secrets**, add `GEMINI_API_KEY = "your-real-key"`.
