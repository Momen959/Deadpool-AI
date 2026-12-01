"""Tests for Section 2.5 deterministic rule-based recommendations and optional LLM fallback."""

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


def test_llm_rephraser_falls_back_cleanly_without_api_key(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    svc = DeadpoolModelService()
    distressed = StartupInput.model_validate({**SAMPLE_PRESETS[3]["payload"], "rephrase_with_llm": True})
    res = svc.predict_one(distressed)
    assert res.advisory_mode == "rule_based"
    assert "flagged" in res.advisory_summary.lower()

    triggered = [r for r in res.recommendations if r.triggered]
    summary, mode = rephrase_with_llm(res.closure_probability, res.risk_tier, triggered, res.advisory_summary)
    assert mode == "rule_based"
    assert summary == res.advisory_summary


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
