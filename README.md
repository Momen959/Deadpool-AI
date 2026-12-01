# Deadpool AI — Startup Closure Early-Warning System

FastAPI inference service and Streamlit frontend built around the Phase 2, Stage A calibrated Random Forest champion model (`champion_pipeline.joblib`).

## Project layout

```text
deadpool/
├── app.py                      # Streamlit frontend (Risk Screener, Batch Portfolio, Benchmark & Audit)
├── pyproject.toml              # Package metadata, Python 3.11–3.14 support, pytest config
├── requirements.txt            # Runtime dependencies (prebuilt wheels across Python 3.11–3.14)
├── artifacts/
│   ├── models/                 # Portable NumPy/JSON champion bundle, .joblib pipeline, config & benchmarks
│   ├── reports/                # Stage A CSV tables (CV, tuning, timing test, leakage audit, comparison)
│   └── archive/                # Original stageA_outputs.zip backup
├── notebooks/
│   ├── Benchmark Notebook.ipynb
│   └── StageB_Recommendations_And_Inference.ipynb
├── scripts/
│   ├── export_portable_model.py # Exports champion_pipeline.joblib to version-agnostic .npz + .json
│   └── run_app.py              # Single-command launcher for FastAPI + Streamlit
├── src/
│   ├── deadpool_features.py    # Stage A custom transformer & Winsorizer
│   └── deadpool/
│       ├── api.py              # FastAPI REST endpoints
│       ├── config.py           # Environment & path configuration
│       ├── model_service.py    # Model loading, driver sensitivity, batch inference
│       ├── portable_model.py   # Pure-NumPy evaluator for the Stage A calibrated RF ensemble
│       ├── recommendations.py  # Section 2.5 rule-based advisory engine & optional LLM rephraser
│       ├── schemas.py          # Pydantic request/response contracts
│       └── ui_client.py        # FastAPI HTTP client & embedded fallback for Streamlit Cloud
└── tests/
    ├── test_api.py
    ├── test_e2e_live.py
    ├── test_features.py
    ├── test_recommendations.py
    └── test_streamlit.py
```

## Setup

Runtime inference uses the version-agnostic `champion_portable.npz` + `champion_portable.json` bundle (numerically equivalent to `champion_pipeline.joblib` within `1e-13`), so Python `3.11`–`3.14` works with prebuilt `scikit-learn` wheels. (Set `DEADPOOL_USE_JOBLIB=1` under `scikit-learn==1.6.1` if you want to load the raw pickle directly.)

```powershell
uv venv --python 3.13 .venv
uv pip install --python .venv/Scripts/python.exe -r requirements.txt
uv pip install --python .venv/Scripts/python.exe -e . --no-deps
```

## Running the API and Streamlit app

Launch both services together:

```powershell
.venv\Scripts\python.exe scripts\run_app.py
```

Or run them separately:

```powershell
# Terminal 1: FastAPI (http://127.0.0.1:8000/docs)
.venv\Scripts\python.exe -m uvicorn deadpool.api:app --host 127.0.0.1 --port 8000

# Terminal 2: Streamlit (http://127.0.0.1:8501)
.venv\Scripts\python.exe -m streamlit run app.py --server.port 8501
```

## API endpoints

- `GET /health` — Model runtime status, champion name, calibration method, tuned threshold (`0.210`).
- `GET /metadata` — Known categorical values, training medians, feature importances, and sample presets.
- `GET /benchmarks` — All five Stage A evaluation and leakage-audit tables.
- `POST /predict` — Single startup closure probability, threshold flag, risk tier, engineered ratios, and local sensitivity drivers.
- `POST /predict/batch` — Bulk JSON scoring (up to 2,000 startups).
- `POST /predict/csv` — CSV upload scoring with schema and row validation.

## Free AI phrasing providers (optional)

Section 2.5 recommendations are always evaluated deterministically from Stage A training thresholds. To optionally rephrase validated findings with free open-weight/free-tier AI APIs, add one of the following keys to `.env` (git-ignored) or Streamlit Cloud **App settings → Secrets**:

- **OpenRouter (no credit card, default `openrouter/free` & `:free` models):** `OPENROUTER_API_KEY="sk-or-..."`
- **Groq (free fast tier, `qwen/qwen3.8-27b` & `openai/gpt-oss-20b`):** `GROQ_API_KEY="gsk_..."` (or `GROQ_TOKEN="gsk_..."`)
- **Google AI Studio (free tier):** `GEMINI_API_KEY="AIza..."`
- **Hugging Face Inference Router:** `HF_TOKEN="hf_..."`
- **Local Ollama (offline, no key):** select `Local Ollama` in the UI with Ollama running on `http://localhost:11434`

## Testing

```powershell
.venv\Scripts\pytest.exe -v
```
