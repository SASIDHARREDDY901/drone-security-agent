# Drone Security Analyst Agent (Prototype)

A simple, deterministic-first security analyst agent for a docked property drone.
Rules run in Python code (`rules.py`) — the LLM only explains alerts and answers
questions grounded in stored events.

## Quick Start (Local, Python 3.12)

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pytest -v
.\.venv\Scripts\streamlit.exe run app.py
```

The app starts in **DEMO MODE** using saved explanations and summaries (no API key
required). Alert rules always execute live in Python.

## Deploy on Streamlit Community Cloud

1. Push this repo to GitHub (make sure `.streamlit/secrets.toml` is ignored).
2. Go to [share.streamlit.io](https://share.streamlit.io/) and create a new app.
3. Select this repo, branch, and main file: `app.py`.
4. Python version is pinned to `3.12` via `.python-version`.
5. (Optional for Phase 3 Live mode) In **App Settings -> Secrets**, add:
   ```toml
   GEMINI_API_KEY = "your-real-key"
   ```
6. Click **Deploy**.

## Current Build Status

- **Phase 1 (done):** `config.py`, `scenarios.py`, `rules.py`, `db.py`, `tests/test_pipeline.py` (14 passing tests).
- **Phase 2 (done):** Simple Streamlit dashboard (`app.py`) + deploy config files.
- **Phase 3 (next):** Chroma memory, Gemini (`gemini-3.8-flash`) Vision + explanations, LangGraph pipeline, grounded chat.
- **Phase 4 (planned):** Polish & edge-case checks.
