"""Rule-based advisory engine (Section 2.5) and optional free multi-provider LLM phrasing."""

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

DEFAULT_LLM_PROVIDER = "openrouter"
LLM_PROVIDERS: dict[str, dict[str, Any]] = {
    "openrouter": {
        "label": "OpenRouter (Free open-weight models)",
        "base_url": "https://openrouter.ai/api/v1",
        "env_keys": ("OPENROUTER_API_KEY", "OPENROUTER_TOKEN"),
        "requires_key": True,
        "default_model": "openrouter/free",
        "models": [
            "openrouter/free",
            "google/gemma-4-31b-it:free",
            "google/gemma-4-26b-a4b-it:free",
            "nvidia/nemotron-3.5-super-vl:free",
            "nvidia/nemotron-3-nano-omni-30b-a3b-reasoning:free",
        ],
    },
    "groq": {
        "label": "Groq (Free fast open-weight tier)",
        "base_url": "https://api.groq.com/openai/v1",
        "env_keys": ("GROQ_API_KEY", "GROQ_TOKEN"),
        "requires_key": True,
        "default_model": "qwen/qwen3.8-27b",
        "models": [
            "qwen/qwen3.8-27b",
            "openai/gpt-oss-20b",
            "openai/gpt-oss-120b",
        ],
    },
    "gemini": {
        "label": "Google AI Studio (Free tier)",
        "base_url": "https://generativelanguage.googleapis.com/v1beta/openai",
        "env_keys": ("GEMINI_API_KEY", "GOOGLE_API_KEY", "GEMINI_TOKEN"),
        "requires_key": True,
        "default_model": "gemini-4-hydrogen",
        "models": [
            "gemini-4-hydrogen",
            "gemma-4-31b-it",
        ],
    },
    "huggingface": {
        "label": "Hugging Face Inference Router",
        "base_url": HF_ROUTER_BASE_URL,
        "env_keys": ("HF_TOKEN", "HUGGINGFACEHUB_API_TOKEN", "DEADPOOL_HF_TOKEN"),
        "requires_key": True,
        "default_model": DEFAULT_HF_MODEL,
        "models": HF_OPEN_SOURCE_MODELS,
    },
    "ollama": {
        "label": "Local Ollama (Offline, no key)",
        "base_url": "http://localhost:11434/v1",
        "env_keys": (),
        "requires_key": False,
        "default_model": "llama3.1:8b",
        "models": [
            "llama3.1:8b",
            "qwen2.5:7b",
            "gemma3:4b",
        ],
    },
}


def get_public_provider_catalog() -> dict[str, dict[str, Any]]:
    """Return provider options for /metadata without exposing any credentials."""
    return {
        pid: {
            "id": pid,
            "label": spec["label"],
            "default_model": spec["default_model"],
            "models": list(spec["models"]),
            "requires_key": bool(spec["requires_key"]),
            "env_keys": list(spec["env_keys"]),
        }
        for pid, spec in LLM_PROVIDERS.items()
    }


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


def _resolve_provider_id(explicit_provider: str | None = None) -> str:
    if explicit_provider and explicit_provider.strip().lower() in LLM_PROVIDERS:
        return explicit_provider.strip().lower()
    env_prov = os.getenv("DEADPOOL_LLM_PROVIDER", "").strip().lower()
    if env_prov in LLM_PROVIDERS:
        return env_prov
    for pid, spec in LLM_PROVIDERS.items():
        if any(os.getenv(k, "").strip() for k in spec["env_keys"]):
            return pid
    return DEFAULT_LLM_PROVIDER


def _resolve_provider_key(provider_id: str, explicit_key: str | None = None) -> str:
    if explicit_key and explicit_key.strip():
        return explicit_key.strip()
    for env_key in LLM_PROVIDERS[provider_id]["env_keys"]:
        val = os.getenv(env_key, "").strip()
        if val:
            return val
    return ""


def _resolve_hf_token(explicit_token: str | None = None) -> str:
    return _resolve_provider_key("huggingface", explicit_token)


def _strip_reasoning_tags(text: str) -> str:
    cleaned = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()
    return cleaned or text.strip()


def rephrase_with_llm(
    closure_probability: float,
    risk_tier: str,
    triggered_items: list[RecommendationItem],
    fallback_summary: str,
    llm_provider: str | None = None,
    llm_model: str | None = None,
    llm_api_key: str | None = None,
    hf_token: str | None = None,
) -> tuple[str, Literal["rule_based", "rule_based_llm_rephrased"], str | None, str | None, str | None]:
    """Optionally rephrase validated rule-based advice using a free OpenAI-compatible provider."""
    if not triggered_items:
        return fallback_summary, "rule_based", None, None, None

    # Honor explicit hf_token when provider wasn't overridden to something else.
    inferred_provider = "huggingface" if (hf_token and not llm_provider) else llm_provider
    provider_id = _resolve_provider_id(inferred_provider)
    spec = LLM_PROVIDERS[provider_id]
    token = _resolve_provider_key(provider_id, llm_api_key or hf_token)

    if spec["requires_key"] and not token:
        env_hint = spec["env_keys"][0] if spec["env_keys"] else "API key"
        return (
            fallback_summary,
            "rule_based",
            provider_id,
            None,
            f"No {env_hint} configured for {spec['label']}; showing deterministic rule summary.",
        )

    base_url = os.getenv("DEADPOOL_LLM_BASE_URL", spec["base_url"]).strip().rstrip("/")
    model = (
        (llm_model or "").strip()
        or os.getenv("DEADPOOL_LLM_MODEL", "").strip()
        or os.getenv("DEADPOOL_HF_MODEL", "").strip()
        or str(spec["default_model"])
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

    headers: dict[str, str] = {}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    if provider_id == "openrouter":
        headers["HTTP-Referer"] = "https://deadpool-ai.streamlit.app"
        headers["X-Title"] = "Deadpool AI"

    note: str | None = None
    body: dict[str, Any] = {
        "model": model,
        "temperature": 0.2,
        "max_tokens": 1024,
        "messages": [
            {
                "role": "system",
                "content": "You rephrase pre-validated financial risk advice accurately without inventing guidance.",
            },
            {"role": "user", "content": prompt},
        ],
    }
    if provider_id == "groq" and "gpt-oss" in model:
        body["reasoning_effort"] = "low"

    try:
        resp = httpx.post(
            f"{base_url}/chat/completions",
            headers=headers,
            json=body,
            timeout=18.0,
        )
        if resp.is_success:
            data = resp.json()
            choice = data["choices"][0]
            msg = choice.get("message", {})
            content = msg.get("content") or ""
            cleaned = _strip_reasoning_tags(str(content))
            actual_model = str(data.get("model") or model)
            if cleaned:
                return cleaned, "rule_based_llm_rephrased", provider_id, actual_model, None
            note = f"{provider_id} returned an empty message; using deterministic rules."
        elif resp.status_code == 402:
            note = f"{provider_id} returned HTTP 402 (credits exhausted); using deterministic rules."
        elif resp.status_code == 429:
            note = f"{provider_id} rate limit reached (HTTP 429); retry shortly or switch free model."
        else:
            note = f"{provider_id} returned HTTP {resp.status_code}; using deterministic rules."
    except Exception:
        note = f"{provider_id} endpoint unreachable; using deterministic rules."

    return fallback_summary, "rule_based", provider_id, None, note
