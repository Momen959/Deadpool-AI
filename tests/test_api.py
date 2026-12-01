"""Integration tests for the Deadpool AI FastAPI endpoints."""

from fastapi.testclient import TestClient
import pytest

from deadpool.api import app


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as tc:
        yield tc


def test_health_and_metadata(client: TestClient):
    health = client.get("/health")
    assert health.status_code == 200
    h_data = health.json()
    assert h_data["status"] == "ok"
    assert h_data["champion_model"] == "Random Forest"
    assert h_data["calibration_method"] == "isotonic"
    assert h_data["sklearn_version"].startswith("1.")

    meta = client.get("/metadata")
    assert meta.status_code == 200
    m_data = meta.json()
    assert len(m_data["presets"]) == 4
    assert "Web3/Crypto" in m_data["categories"]["Domain"]
    assert "Funding_to_Burn" in m_data["training_medians"]
    assert "burn_to_funding_high" in m_data["rule_thresholds"]
    assert "openrouter" in m_data["llm_providers"]
    assert "groq" in m_data["llm_providers"]
    assert "meta-llama/Llama-3.1-8B-Instruct" in m_data["hf_open_source_models"]
    assert len(m_data["feature_importances"]) > 10


def test_benchmarks_returns_all_stage_a_tables(client: TestClient):
    resp = client.get("/benchmarks")
    assert resp.status_code == 200
    data = resp.json()
    assert len(data["cv_benchmark"]) == 6
    assert len(data["threshold_tuning"]) == 6
    assert len(data["timing_risk_test"]) == 2
    assert len(data["leakage_timing_audit"]) == 16
    assert len(data["phase1_vs_phase2"]) == 4


def test_predict_ignores_excluded_timing_columns(client: TestClient):
    base_payload = {
        "company_name": "Timing Audit Check",
        "Domain": "FinTech",
        "Founding_Year": 2020,
        "Funding_Stage": "Series A",
        "Total_Funding_USD_Millions": 8.0,
        "Revenue_ARR_Millions": 3.2,
        "Monthly_Burn_Rate_Millions": 0.85,
        "Runway_Months_2024": 8.5,
        "Peak_Headcount_2023": 52,
        "Investor_Tier": "Tier 2 (Mid-size VC)",
        "AI_Adoption_Level": "Medium",
    }
    resp_safe = client.post("/predict", json=base_payload)
    assert resp_safe.status_code == 200
    d_safe = resp_safe.json()
    assert d_safe["company_name"] == "Timing Audit Check"
    assert d_safe["warnings"] == []
    assert len(d_safe["drivers"]) == 10
    assert len(d_safe["recommendations"]) == 5
    assert d_safe["advisory_mode"] == "rule_based"
    assert d_safe["flagged"] is True

    with_timing = {**base_payload, "Layoffs_2024_2025": 40, "Current_Headcount_2026": 5}
    resp_timing = client.post("/predict", json=with_timing)
    assert resp_timing.status_code == 200
    d_timing = resp_timing.json()
    assert d_timing["closure_probability"] == d_safe["closure_probability"]
    assert any(r["rule_id"] == "layoff_ratio_high" and r["triggered"] for r in d_timing["recommendations"])
    assert any("ignored" in w.lower() for w in d_timing["warnings"])


def test_predict_edge_cases_and_validation_errors(client: TestClient):
    edge_payload = {
        "Domain": "UnseenSector",
        "Founding_Year": 2022,
        "Funding_Stage": "Seed",
        "Total_Funding_USD_Millions": 1.0,
        "Revenue_ARR_Millions": 0.2,
        "Monthly_Burn_Rate_Millions": 0.0,
        "Runway_Months_2024": 12.0,
        "Peak_Headcount_2023": 0,
        "Investor_Tier": "Bootstrapped",
        "AI_Adoption_Level": "Unknown",
    }
    resp = client.post("/predict", json=edge_payload)
    assert resp.status_code == 200
    data = resp.json()
    assert 0.0 <= data["closure_probability"] <= 1.0
    assert data["engineered_features"]["Funding_to_Burn"] is None
    assert len(data["warnings"]) == 3

    bad_payload = {**edge_payload, "Founding_Year": 1800}
    bad_resp = client.post("/predict", json=bad_payload)
    assert bad_resp.status_code == 422


def test_predict_batch_and_csv_endpoints(client: TestClient):
    presets = client.get("/metadata").json()["presets"]
    items = [p["payload"] for p in presets]
    batch_resp = client.post("/predict/batch", json={"items": items})
    assert batch_resp.status_code == 200
    b_data = batch_resp.json()
    assert b_data["summary"]["total"] == 4
    assert b_data["summary"]["flagged_count"] >= 2

    csv_body = (
        "company_name,Domain,Founding_Year,Funding_Stage,Total_Funding_USD_Millions,"
        "Revenue_ARR_Millions,Monthly_Burn_Rate_Millions,Runway_Months_2024,Peak_Headcount_2023,"
        "Investor_Tier,AI_Adoption_Level\n"
        'Alpha,FinTech,2019,Series B,45.0,18.0,1.2,24.0,110,"Tier 1 (e.g. Sequoia, a16z)",High\n'
        'Beta,Web3/Crypto,2021,Seed,2.0,0.1,0.55,3.5,32,"Tier 3 (Angel/Seed)",Low\n'
    )
    csv_resp = client.post("/predict/csv", files={"file": ("portfolio.csv", csv_body.encode(), "text/csv")})
    assert csv_resp.status_code == 200
    c_data = csv_resp.json()
    assert c_data["summary"]["total"] == 2
    assert c_data["predictions"][0]["risk_tier"] == "Low"
    assert c_data["predictions"][1]["risk_tier"] == "High"

    # Error paths: wrong file type, empty CSV, missing column
    bad_ext = client.post("/predict/csv", files={"file": ("portfolio.txt", b"hello", "text/plain")})
    assert bad_ext.status_code == 400

    empty_csv = client.post("/predict/csv", files={"file": ("empty.csv", b"   ", "text/csv")})
    assert empty_csv.status_code == 400

    missing_col = client.post("/predict/csv", files={"file": ("bad.csv", b"Domain,Founding_Year\nFinTech,2020\n", "text/csv")})
    assert missing_col.status_code == 422
