"""Rule-based advisory engine (Section 2.5) and optional Hugging Face open-source LLM phrasing."""

from __future__ import annotations

import os
import re
from typing import Any, Literal

import httpx

from deadpool.schemas import RecommendationItem, StartupInput

RUNWAY_CRITICAL_MONTHS = 6.0
DEFAULT_LAYOFF_RATIO_THRESHOLD = 0.15

HF_ROUTER_BASE_URL = "https://router.huggingface.co/v1"
DEFAULT_HF_MODEL = "meta-llama/Llama-3.1-8B-Instruct"
HF_OPEN_SOURCE_MODELS: list[str] = [
    "meta-llama/Llama-3.1-8B-Instruct",
    "Qwen/Qwen2.5-7B-Instruct",
    "mistralai/Mistral-7B-Instruct-v0.3",
    "deepseek-ai/DeepSeek-R1:fastest",
    "google/gemma-2-9b-it",
]


def derive_training_thresholds(
    training_medians: dict[str, float],
    training_means: dict[str, float],
    training_stds: dict[str, float],
) -> dict[str, dict[str, Any]]:
    """Derive rule thresholds from fitted Stage A training statistics."""
    burn_fund_mean = float(training_means["Burn_Funding_Ratio"])
    burn_emp_q75_approx = float(training_means["Burn_per_Employee"] + 0.67449 * training_stds["Burn_per_Employee"])
    # Right-skewed positive efficiency metrics: lower tail (half the training median) flags severe capital drag.
    rev_to_burn_low = float(training_medians["Revenue_to_Burn"] * 0.5)
    fund_eff_low = float(training_medians["Funding_Efficiency"] * 0.5)
    layoff_thr = float(os.getenv("DEADPOOL_LAYOFF_THRESHOLD", str(DEFAULT_LAYOFF_RATIO_THRESHOLD)))

    return {
        "runway_below_6m": {
            "threshold": RUNWAY_CRITICAL_MONTHS,
            "source": "Section 2.5 policy floor (6.0 months)",
        },
        "burn_to_funding_high": {
            "threshold": round(burn_fund_mean, 4),
            "source": f"Stage A training mean ({burn_fund_mean:.4f}; median {training_medians['Burn_Funding_Ratio']:.4f})",
        },
        "layoff_ratio_high": {
            "threshold": round(layoff_thr, 4),
            "source": "Configurable advisory policy (Layoff_Ratio excluded from Stage A training artifacts)",
        },
        "burn_per_employee_high": {
            "threshold": round(burn_emp_q75_approx, 4),
            "source": f"Stage A training upper quartile est. mean+0.6745*std ({burn_emp_q75_approx:.4f})",
        },
        "revenue_to_burn_low": {
            "threshold": round(rev_to_burn_low, 4),
            "source": f"Half of Stage A training median (0.5 * {training_medians['Revenue_to_Burn']:.4f})",
        },
        "funding_efficiency_low": {
            "threshold": round(fund_eff_low, 4),
            "source": f"Half of Stage A training median (0.5 * {training_medians['Funding_Efficiency']:.4f})",
        },
    }


def evaluate_rule_based_recommendations(
    item: StartupInput,
    engineered: dict[str, float | None],
    rule_thresholds: dict[str, dict[str, Any]],
) -> tuple[list[RecommendationItem], str]:
    """Evaluate Section 2.5 deterministic financial rules without calling an LLM."""
    items: list[RecommendationItem] = []

    # Rule 1: Runway below 6 months
    runway_thr = float(rule_thresholds["runway_below_6m"]["threshold"])
    runway_val = float(item.Runway_Months_2024)
    items.append(
        RecommendationItem(
            rule_id="runway_below_6m",
            rule_name="Runway below 6 months",
            triggered=runway_val < runway_thr,
            metric_name="Runway_Months_2024",
            metric_value=round(runway_val, 2),
            threshold_value=runway_thr,
            threshold_source=rule_thresholds["runway_below_6m"]["source"],
            recommendation="Focus on extending the runway and reducing monthly burn.",
            severity="high" if runway_val < runway_thr else "ok",
        )
    )

    # Rule 2: Burn-to-funding ratio above training threshold
    bf_thr = float(rule_thresholds["burn_to_funding_high"]["threshold"])
    bf_val = engineered.get("Burn_Funding_Ratio")
    bf_triggered = bf_val is not None and bf_val > bf_thr
    items.append(
        RecommendationItem(
            rule_id="burn_to_funding_high",
            rule_name="Burn-to-funding ratio above threshold",
            triggered=bf_triggered,
            metric_name="Burn_Funding_Ratio",
            metric_value=round(bf_val, 4) if bf_val is not None else None,
            threshold_value=bf_thr,
            threshold_source=rule_thresholds["burn_to_funding_high"]["source"],
            recommendation="Your burn rate is high relative to available funding.",
            severity="high" if bf_triggered else "ok",
        )
    )

    # Rule 3: Layoff ratio (if optionally supplied for advisory check) or pre-layoff Burn per Employee
    if item.Layoffs_2024_2025 is not None and item.Peak_Headcount_2023 > 0:
        layoff_ratio = float(item.Layoffs_2024_2025) / float(item.Peak_Headcount_2023)
        layoff_thr = float(rule_thresholds["layoff_ratio_high"]["threshold"])
        layoff_triggered = layoff_ratio > layoff_thr
        items.append(
            RecommendationItem(
                rule_id="layoff_ratio_high",
                rule_name="Layoff ratio above threshold (advisory only)",
                triggered=layoff_triggered,
                metric_name="Layoff_Ratio",
                metric_value=round(layoff_ratio, 4),
                threshold_value=layoff_thr,
                threshold_source=rule_thresholds["layoff_ratio_high"]["source"],
                recommendation="Review workforce costs and hiring plans.",
                severity="medium" if layoff_triggered else "ok",
            )
        )
    else:
        bpe_thr = float(rule_thresholds["burn_per_employee_high"]["threshold"])
        bpe_val = engineered.get("Burn_per_Employee")
        bpe_triggered = bpe_val is not None and bpe_val > bpe_thr
        items.append(
            RecommendationItem(
                rule_id="burn_per_employee_high",
                rule_name="Workforce burn per employee above threshold",
                triggered=bpe_triggered,
                metric_name="Burn_per_Employee",
                metric_value=round(bpe_val, 4) if bpe_val is not None else None,
                threshold_value=bpe_thr,
                threshold_source=rule_thresholds["burn_per_employee_high"]["source"],
                recommendation="Review workforce costs and hiring plans.",
                severity="medium" if bpe_triggered else "ok",
            )
        )

    # Rule 4: Revenue-to-burn below lower-tail threshold
    rtb_thr = float(rule_thresholds["revenue_to_burn_low"]["threshold"])
    rtb_val = engineered.get("Revenue_to_Burn")
    rtb_triggered = rtb_val is not None and rtb_val < rtb_thr
    items.append(
        RecommendationItem(
            rule_id="revenue_to_burn_low",
            rule_name="Revenue-to-burn below lower threshold",
            triggered=rtb_triggered,
            metric_name="Revenue_to_Burn",
            metric_value=round(rtb_val, 4) if rtb_val is not None else None,
            threshold_value=rtb_thr,
            threshold_source=rule_thresholds["revenue_to_burn_low"]["source"],
            recommendation="Annual revenue covers less than typical peers relative to burn; prioritize ARR conversion or burn cuts.",
            severity="medium" if rtb_triggered else "ok",
        )
    )

    # Rule 5: Funding efficiency below lower-tail threshold
    fe_thr = float(rule_thresholds["funding_efficiency_low"]["threshold"])
    fe_val = engineered.get("Funding_Efficiency")
    fe_triggered = fe_val is not None and fe_val < fe_thr
    items.append(
        RecommendationItem(
            rule_id="funding_efficiency_low",
            rule_name="Funding efficiency below lower threshold",
            triggered=fe_triggered,
            metric_name="Funding_Efficiency",
            metric_value=round(fe_val, 4) if fe_val is not None else None,
            threshold_value=fe_thr,
            threshold_source=rule_thresholds["funding_efficiency_low"]["source"],
            recommendation="ARR generated per dollar raised trails training peers; tighten capital allocation.",
            severity="medium" if fe_triggered else "ok",
        )
    )

    triggered = [r for r in items if r.triggered]
    if not triggered:
        summary = (
            "No financial distress rules triggered: runway, burn-to-funding ratio, and efficiency metrics "
            "sit within healthy training baselines."
        )
    else:
        advice_lines = " ".join(r.recommendation for r in triggered)
        summary = f"{len(triggered)} financial rule(s) flagged: {advice_lines}"

    return items, summary


def _resolve_hf_token(explicit_token: str | None = None) -> str:
    if explicit_token and explicit_token.strip():
        return explicit_token.strip()
    for env_key in ("HF_TOKEN", "HUGGINGFACEHUB_API_TOKEN", "DEADPOOL_HF_TOKEN"):
        val = os.getenv(env_key, "").strip()
        if val:
            return val
    return ""


def _strip_reasoning_tags(text: str) -> str:
    cleaned = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()
    return cleaned or text.strip()


def rephrase_with_llm(
    closure_probability: float,
    risk_tier: str,
    triggered_items: list[RecommendationItem],
    fallback_summary: str,
    llm_model: str | None = None,
    hf_token: str | None = None,
) -> tuple[str, Literal["rule_based", "rule_based_llm_rephrased"], str | None, str | None]:
    """Optionally rephrase validated rule-based advice via Hugging Face Inference Providers."""
    if not triggered_items:
        return fallback_summary, "rule_based", None, None

    token = _resolve_hf_token(hf_token)
    if not token:
        return fallback_summary, "rule_based", None, "No HF_TOKEN configured; showing deterministic rule summary."

    base_url = os.getenv("DEADPOOL_LLM_BASE_URL", HF_ROUTER_BASE_URL).strip().rstrip("/")
    model = (
        (llm_model or "").strip()
        or os.getenv("DEADPOOL_HF_MODEL", "").strip()
        or os.getenv("DEADPOOL_LLM_MODEL", "").strip()
        or DEFAULT_HF_MODEL
    )

    rules_bullet_list = "\n".join(
        f"- {r.rule_name} ({r.metric_name}={r.metric_value}, threshold={r.threshold_value}): {r.recommendation}"
        for r in triggered_items
    )
    prompt = (
        f"Calibrated closure probability: {closure_probability:.1%} (Risk tier: {risk_tier}).\n"
        f"Validated rule findings:\n{rules_bullet_list}\n\n"
        "Rephrase ONLY these validated recommendations into 2 concise, supportive sentences for a founder. "
        "Do not invent any new advice, metrics, or numbers."
    )

    note: str | None = None
    try:
        resp = httpx.post(
            f"{base_url}/chat/completions",
            headers={"Authorization": f"Bearer {token}"},
            json={
                "model": model,
                "temperature": 0.2,
                "max_tokens": 180,
                "messages": [
                    {
                        "role": "system",
                        "content": "You rephrase pre-validated financial risk advice accurately without inventing guidance.",
                    },
                    {"role": "user", "content": prompt},
                ],
            },
            timeout=15.0,
        )
        if resp.is_success:
            content = resp.json()["choices"][0]["message"]["content"]
            cleaned = _strip_reasoning_tags(str(content))
            if cleaned:
                return cleaned, "rule_based_llm_rephrased", model, None
        elif resp.status_code == 402:
            note = "Hugging Face returned HTTP 402 (Inference Providers credits needed); using deterministic rules."
        else:
            note = f"Hugging Face returned HTTP {resp.status_code}; using deterministic rules."
    except Exception:
        note = "Hugging Face endpoint unreachable; using deterministic rules."

    return fallback_summary, "rule_based", None, note
