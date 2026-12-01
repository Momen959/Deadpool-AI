"""Tests for Section 2.5 deterministic rule-based recommendations and optional Hugging Face LLM rephrasing."""

from __future__ import annotations

from http.server import BaseHTTPRequestHandler, HTTPServer
import json
import threading

import pytest

from deadpool.model_service import DeadpoolModelService, SAMPLE_PRESETS
from deadpool.recommendations import (
    evaluate_rule_based_recommendations,
    rephrase_with_llm,
)
from deadpool.schemas import StartupInput


def test_rule_based_recommendations_healthy_vs_distressed():
    svc = DeadpoolModelService()

    healthy = StartupInput.model_validate(SAMPLE_PRESETS[0]["payload"])
    res_healthy = svc.predict_one(healthy)
    assert res_healthy.advisory_mode == "rule_based"
    assert not any(r.triggered for r in res_healthy.recommendations)
    assert "healthy" in res_healthy.advisory_summary.lower()

    distressed = StartupInput.model_validate(SAMPLE_PRESETS[3]["payload"])
    res_distressed = svc.predict_one(distressed)
    triggered_ids = {r.rule_id for r in res_distressed.recommendations if r.triggered}
    assert "runway_below_6m" in triggered_ids
    assert "burn_to_funding_high" in triggered_ids
    assert "burn_per_employee_high" in triggered_ids
    assert any(
        r.recommendation == "Focus on extending the runway and reducing monthly burn."
        for r in res_distressed.recommendations
        if r.triggered
    )
    assert any(
        r.recommendation == "Your burn rate is high relative to available funding."
        for r in res_distressed.recommendations
        if r.triggered
    )


def test_optional_layoff_rule_triggers_without_changing_ml_probability():
    svc = DeadpoolModelService()
    base = StartupInput.model_validate(SAMPLE_PRESETS[0]["payload"])
    with_layoffs = StartupInput.model_validate({**SAMPLE_PRESETS[0]["payload"], "Layoffs_2024_2025": 35})

    res_base = svc.predict_one(base)
    res_layoffs = svc.predict_one(with_layoffs)

    assert res_layoffs.closure_probability == res_base.closure_probability
    layoff_rules = [r for r in res_layoffs.recommendations if r.rule_id == "layoff_ratio_high"]
    assert len(layoff_rules) == 1
    assert layoff_rules[0].triggered is True
    assert layoff_rules[0].recommendation == "Review workforce costs and hiring plans."


def test_hf_rephraser_falls_back_cleanly_without_token(monkeypatch: pytest.MonkeyPatch):
    for key in ("HF_TOKEN", "HUGGINGFACEHUB_API_TOKEN", "DEADPOOL_HF_TOKEN"):
        monkeypatch.delenv(key, raising=False)
    svc = DeadpoolModelService()
    distressed = StartupInput.model_validate({**SAMPLE_PRESETS[3]["payload"], "rephrase_with_llm": True})
    res = svc.predict_one(distressed)
    assert res.advisory_mode == "rule_based"
    assert res.advisory_model is None
    assert "flagged" in res.advisory_summary.lower()

    triggered = [r for r in res.recommendations if r.triggered]
    summary, mode, model, note = rephrase_with_llm(res.closure_probability, res.risk_tier, triggered, res.advisory_summary)
    assert mode == "rule_based"
    assert model is None
    assert note is not None
    assert summary == res.advisory_summary


def test_hf_rephraser_calls_router_with_open_source_model(monkeypatch: pytest.MonkeyPatch):
    captured: dict[str, object] = {}

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            captured["path"] = self.path
            captured["auth"] = self.headers.get("Authorization")
            captured["model"] = body.get("model")
            payload = {
                "choices": [
                    {
                        "message": {
                            "content": "<think>internal</think>Extend runway above 6 months and trim monthly cash burn relative to available funding."
                        }
                    }
                ]
            }
            raw = json.dumps(payload).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def log_message(self, format, *args):
            return

    server = HTTPServer(("127.0.0.1", 0), Handler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    try:
        monkeypatch.setenv("DEADPOOL_LLM_BASE_URL", f"http://127.0.0.1:{port}/v1")
        monkeypatch.setenv("HF_TOKEN", "hf_test_token_123")
        svc = DeadpoolModelService()
        distressed = StartupInput.model_validate(
            {
                **SAMPLE_PRESETS[3]["payload"],
                "rephrase_with_llm": True,
                "llm_model": "Qwen/Qwen2.5-7B-Instruct",
            }
        )
        res = svc.predict_one(distressed)
        assert captured["path"] == "/v1/chat/completions"
        assert captured["auth"] == "Bearer hf_test_token_123"
        assert captured["model"] == "Qwen/Qwen2.5-7B-Instruct"
        assert res.advisory_mode == "rule_based_llm_rephrased"
        assert res.advisory_model == "Qwen/Qwen2.5-7B-Instruct"
        assert res.advisory_note is None
        assert "<think>" not in res.advisory_summary
        assert "Extend runway above 6 months" in res.advisory_summary
    finally:
        server.shutdown()
        server.server_close()


def test_evaluate_rule_based_directly_on_zero_denominator_engineered_features():
    svc = DeadpoolModelService()
    item = StartupInput(
        Domain="FinTech",
        Founding_Year=2022,
        Funding_Stage="Seed",
        Total_Funding_USD_Millions=2.0,
        Revenue_ARR_Millions=0.5,
        Monthly_Burn_Rate_Millions=0.0,
        Runway_Months_2024=4.0,
        Peak_Headcount_2023=0,
        Investor_Tier="Bootstrapped",
        AI_Adoption_Level="Unknown",
    )
    items, summary = evaluate_rule_based_recommendations(
        item=item,
        engineered={"Burn_Funding_Ratio": 0.0, "Burn_per_Employee": None, "Revenue_to_Burn": None, "Funding_Efficiency": 0.16},
        rule_thresholds=svc.rule_thresholds,
    )
    triggered = {r.rule_id for r in items if r.triggered}
    assert "runway_below_6m" in triggered
    assert "funding_efficiency_low" in triggered
    assert "Focus on extending the runway" in summary


def test_load_local_env_populates_without_overwriting(tmp_path, monkeypatch: pytest.MonkeyPatch):
    from deadpool.config import load_local_env

    env_file = tmp_path / ".env"
    env_file.write_text(
        '# comment\nDUMMY_HF_TEST="hf_from_file"\nexport DUMMY_OVERRIDE_TEST=from_file\n',
        encoding="utf-8",
    )
    monkeypatch.delenv("DUMMY_HF_TEST", raising=False)
    monkeypatch.setenv("DUMMY_OVERRIDE_TEST", "already_set")

    load_local_env(env_file, force=True)
    import os

    assert os.getenv("DUMMY_HF_TEST") == "hf_from_file"
    assert os.getenv("DUMMY_OVERRIDE_TEST") == "already_set"
