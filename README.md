# Deadpool AI — Startup Closure Early-Warning System

FastAPI inference service and Streamlit frontend built around the Phase 2, Stage A calibrated Random Forest champion model (`champion_pipeline.joblib`).

## Project layout

```text
deadpool/
├── app.py                      # Streamlit frontend (Risk Screener, Batch Portfolio, Benchmark & Audit)
├── pyproject.toml              # Package metadata, runtime pins (scikit-learn==1.6.1), pytest config
├── requirements.txt            # Pinned dependencies matching Stage A artifacts
├── artifacts/
│   ├── models/                 # Champion pipeline, config, and 6 benchmark .joblib files
│   ├── reports/                # Stage A CSV tables (CV, tuning, timing test, leakage audit, comparison)
│   └── archive/                # Original stageA_outputs.zip backup
├── notebooks/
│   └── Benchmark Notebook.ipynb
├── scripts/
│   └── run_app.py              # Single-command launcher for FastAPI + Streamlit
├── src/
│   ├── deadpool_features.py    # Stage A custom transformer & Winsorizer (importable for unpickling)
│   └── deadpool/
│       ├── api.py              # FastAPI REST endpoints
│       ├── config.py           # Environment & path configuration
│       ├── model_service.py    # Model loading, driver sensitivity, batch inference
│       ├── schemas.py          # Pydantic request/response contracts
│       └── ui_client.py        # Synchronous HTTP client used by Streamlit
└── tests/
    ├── test_features.py
    ├── test_api.py
    └── test_streamlit.py
```

## Setup

The serialized Stage A `.joblib` models were exported on `scikit-learn==1.6.1`. Use Python `3.11`–`3.13` with `scikit-learn==1.6.1`:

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

## Testing

```powershell
.venv\Scripts\pytest.exe -v
```
