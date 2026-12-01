"""Deadpool AI Streamlit Application — Early-Warning Startup Closure Screener."""

from __future__ import annotations

import html
import io
import os
from pathlib import Path
import sys
from typing import Any

import altair as alt
import pandas as pd
import streamlit as st

SRC_DIR = Path(__file__).resolve().parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from deadpool.config import load_local_env  # noqa: E402
from deadpool.ui_client import (  # noqa: E402
    ApiClientError,
    DeadpoolApiClient,
    LocalModelClient,
    build_driver_chart_df,
    format_driver_value,
)

load_local_env()

st.set_page_config(
    page_title="Deadpool AI · Closure Early Warning",
    page_icon=":material/monitoring:",
    layout="wide",
    initial_sidebar_state="expanded",
)

CUSTOM_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700&display=swap');

html, body, [class*="css"] {
    font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, sans-serif;
}

.block-container {
    padding-top: 1.75rem;
    padding-bottom: 2.5rem;
    max-width: 1240px;
}

h1, h2, h3 {
    color: #0F172A;
    letter-spacing: -0.02em;
}

.dp-header {
    border-bottom: 1px solid #DFE5EE;
    padding-bottom: 1rem;
    margin-bottom: 1.25rem;
}

.dp-title {
    font-size: 1.85rem;
    font-weight: 700;
    color: #0F172A;
    margin: 0;
    line-height: 1.2;
}

.dp-subtitle {
    font-size: 0.96rem;
    color: #475569;
    margin-top: 0.35rem;
    margin-bottom: 0;
    max-width: 72ch;
}

.dp-panel {
    background: #FFFFFF;
    border: 1px solid #DFE5EE;
    border-radius: 10px;
    padding: 1.15rem 1.25rem;
}

.dp-verdict {
    border-radius: 10px;
    border: 1px solid #DFE5EE;
    border-left-width: 5px;
    padding: 1.15rem 1.25rem;
    margin-bottom: 1rem;
}

.dp-verdict-low {
    background: #F0FDFA;
    border-color: #CCFBF1;
    border-left-color: #0F766E;
}

.dp-verdict-watchlist {
    background: #FFFBEB;
    border-color: #FEF3C7;
    border-left-color: #B45309;
}

.dp-verdict-high {
    background: #FEF2F2;
    border-color: #FECACA;
    border-left-color: #B91C1C;
}

.dp-verdict-label {
    font-size: 0.85rem;
    font-weight: 600;
    margin-bottom: 0.25rem;
}

.dp-verdict-prob {
    font-size: 2.35rem;
    font-weight: 700;
    font-variant-numeric: tabular-nums;
    color: #0F172A;
    line-height: 1.1;
    margin: 0.1rem 0 0.4rem 0;
}

.dp-verdict-meta {
    font-size: 0.9rem;
    color: #334155;
    font-variant-numeric: tabular-nums;
}

.dp-stat-grid {
    display: grid;
    grid-template-columns: repeat(3, minmax(0, 1fr));
    gap: 0.75rem;
    margin-bottom: 1rem;
}

.dp-stat {
    background: #FFFFFF;
    border: 1px solid #DFE5EE;
    border-radius: 8px;
    padding: 0.75rem 0.9rem;
}

.dp-stat-k {
    font-size: 0.78rem;
    color: #64748B;
    margin-bottom: 0.2rem;
}

.dp-stat-v {
    font-size: 1.2rem;
    font-weight: 700;
    color: #0F172A;
    font-variant-numeric: tabular-nums;
}

.dp-badge {
    display: inline-block;
    padding: 0.22rem 0.55rem;
    border-radius: 6px;
    font-size: 0.78rem;
    font-weight: 600;
    font-variant-numeric: tabular-nums;
}

.dp-badge-ok {
    background: #ECFDF5;
    color: #065F46;
    border: 1px solid #A7F3D0;
}

.dp-badge-err {
    background: #FEF2F2;
    color: #991B1B;
    border: 1px solid #FECACA;
}

@media (max-width: 720px) {
    .dp-stat-grid {
        grid-template-columns: 1fr;
    }
}
</style>
"""

st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

RATIO_LABELS = {
    "Funding_Efficiency": "Funding Efficiency (ARR / (Funding + 1))",
    "Funding_to_Burn": "Funding-to-Burn (Months of Cash)",
    "Burn_Funding_Ratio": "Burn / (Funding + 1)",
    "Revenue_to_Burn": "Revenue-to-Burn Coverage",
    "Revenue_per_Employee": "ARR per Employee ($M)",
    "Funding_per_Employee": "Funding per Employee ($M)",
    "Burn_per_Employee": "Monthly Burn per Employee ($M)",
    "Company_Age": "Company Age (Years to 2026)",
}


def _configured_setting(key: str) -> str:
    env_val = os.getenv(key, "").strip()
    if env_val:
        return env_val
    try:
        sec_val = str(st.secrets.get(key, "")).strip()
        if sec_val:
            return sec_val
    except Exception:
        pass
    return ""


def _configured_api_url() -> str:
    return _configured_setting("DEADPOOL_API_URL").rstrip("/")


def _configured_provider_key(providers: dict[str, Any], provider_id: str) -> str:
    for env_key in providers.get(provider_id, {}).get("env_keys", []):
        val = _configured_setting(env_key)
        if val:
            return val
    return ""


@st.cache_resource(show_spinner="Loading Stage A model pipeline...")
def _get_local_client(cache_version: str = "2026-12-01-r4") -> LocalModelClient:
    _ = cache_version
    return LocalModelClient()


@st.cache_data(ttl=60, show_spinner=False)
def fetch_metadata(mode_key: str, _client: Any) -> dict[str, Any]:
    return _client.metadata()


@st.cache_data(ttl=60, show_spinner=False)
def fetch_benchmarks(mode_key: str, _client: Any) -> dict[str, Any]:
    return _client.benchmarks()


def _apply_preset_to_state(preset_payload: dict[str, Any]) -> None:
    st.session_state["form_company_name"] = preset_payload.get("company_name") or ""
    st.session_state["form_Domain"] = preset_payload["Domain"]
    st.session_state["form_Founding_Year"] = int(preset_payload["Founding_Year"])
    st.session_state["form_Funding_Stage"] = preset_payload["Funding_Stage"]
    st.session_state["form_Investor_Tier"] = preset_payload["Investor_Tier"]
    st.session_state["form_AI_Adoption_Level"] = preset_payload["AI_Adoption_Level"]
    st.session_state["form_Total_Funding"] = float(preset_payload["Total_Funding_USD_Millions"])
    st.session_state["form_Revenue_ARR"] = float(preset_payload["Revenue_ARR_Millions"])
    st.session_state["form_Monthly_Burn"] = float(preset_payload["Monthly_Burn_Rate_Millions"])
    st.session_state["form_Runway"] = float(preset_payload["Runway_Months_2024"])
    st.session_state["form_Peak_Headcount"] = int(preset_payload["Peak_Headcount_2023"])
    st.session_state["form_use_layoffs_rule"] = False
    st.session_state["form_layoffs_count"] = 0
    st.session_state["form_rephrase_llm"] = False


def _ensure_form_state(
    presets: list[dict[str, Any]],
    providers: dict[str, Any],
    default_provider: str = "openrouter",
) -> None:
    if "form_Domain" not in st.session_state and presets:
        _apply_preset_to_state(presets[0]["payload"])
    if "form_llm_provider" not in st.session_state or st.session_state["form_llm_provider"] not in providers:
        # Auto-select the first provider that already has a configured API key, else default_provider.
        chosen = next(
            (pid for pid in providers if _configured_provider_key(providers, pid)),
            default_provider,
        )
        st.session_state["form_llm_provider"] = chosen
    pid = st.session_state["form_llm_provider"]
    if "form_llm_model" not in st.session_state:
        st.session_state["form_llm_model"] = providers.get(pid, {}).get("default_model", "openrouter/free")


def _on_provider_change(providers: dict[str, Any]) -> None:
    pid = st.session_state.get("form_llm_provider", "openrouter")
    st.session_state["form_llm_model"] = providers.get(pid, {}).get("default_model", "openrouter/free")
    st.session_state["form_llm_api_key"] = ""


def _current_form_payload(providers: dict[str, Any] | None = None) -> dict[str, Any]:
    name = st.session_state.get("form_company_name", "").strip()
    layoffs = (
        float(st.session_state.get("form_layoffs_count", 0))
        if st.session_state.get("form_use_layoffs_rule", False)
        else None
    )
    pid = st.session_state.get("form_llm_provider")
    api_key = st.session_state.get("form_llm_api_key", "").strip()
    if not api_key and providers and pid:
        api_key = _configured_provider_key(providers, pid)
    model = (st.session_state.get("form_llm_model") or "").strip() or None
    return {
        "company_name": name or None,
        "Domain": st.session_state["form_Domain"],
        "Founding_Year": int(st.session_state["form_Founding_Year"]),
        "Funding_Stage": st.session_state["form_Funding_Stage"],
        "Total_Funding_USD_Millions": float(st.session_state["form_Total_Funding"]),
        "Revenue_ARR_Millions": float(st.session_state["form_Revenue_ARR"]),
        "Monthly_Burn_Rate_Millions": float(st.session_state["form_Monthly_Burn"]),
        "Runway_Months_2024": float(st.session_state["form_Runway"]),
        "Peak_Headcount_2023": int(st.session_state["form_Peak_Headcount"]),
        "Investor_Tier": st.session_state["form_Investor_Tier"],
        "AI_Adoption_Level": st.session_state["form_AI_Adoption_Level"],
        "Layoffs_2024_2025": layoffs,
        "rephrase_with_llm": bool(st.session_state.get("form_rephrase_llm", False)),
        "llm_provider": pid,
        "llm_model": model,
        "llm_api_key": api_key or None,
    }


def _render_sidebar(api_url_init: str) -> tuple[str, str, Any | None, dict[str, Any] | None]:
    with st.sidebar:
        st.markdown("### Deadpool AI")
        st.caption("Early-warning startup closure risk platform (Phase 2 · Stage A Champion)")

        workspace = st.radio(
            "Workspace",
            ["Startup Risk Screener", "Batch Portfolio", "Benchmark & Timing Audit"],
            label_visibility="collapsed",
        )

        st.divider()
        api_url = (
            st.text_input(
                "FastAPI endpoint (optional)",
                value=api_url_init,
                key="api_url_input",
                placeholder="Leave blank for standalone embedded mode",
            )
            .strip()
            .rstrip("/")
        )
        client: Any | None = None
        health_info: dict[str, Any] | None = None
        badge_label = "API connected"

        if api_url:
            try:
                client = DeadpoolApiClient(api_url, timeout=4.0)
                health_info = client.health()
            except ApiClientError as exc:
                st.markdown('<span class="dp-badge dp-badge-err">API offline</span>', unsafe_allow_html=True)
                st.error(str(exc))
                st.code(".venv\\Scripts\\python.exe -m uvicorn deadpool.api:app --port 8000", language="powershell")
                client = None
        else:
            # Prefer a running local FastAPI backend if present; otherwise run embedded for Streamlit Cloud.
            probe_url = os.getenv("DEADPOOL_LOCAL_PROBE_URL", "http://127.0.0.1:8000").strip().rstrip("/")
            try:
                local_api = DeadpoolApiClient(probe_url, timeout=1.0)
                health_info = local_api.health()
                client = local_api
                api_url = probe_url
            except ApiClientError:
                client = _get_local_client()
                health_info = client.health()
                badge_label = "Standalone model ready"

        if health_info is not None:
            st.markdown(f'<span class="dp-badge dp-badge-ok">{badge_label}</span>', unsafe_allow_html=True)
            st.caption(
                f"Model: {health_info['champion_model']} ({health_info['calibration_method']})  \n"
                f"Alert threshold: {health_info['threshold']:.3f} · Precision floor: {health_info['precision_floor']:.0%}"
            )

        st.divider()
        st.caption(
            "Timing-safe mode: 2024–2025 layoffs and 2026 headcount are excluded so predictions "
            "reflect early financial risk rather than post-closure symptoms."
        )
    return workspace, api_url or "embedded", client, health_info


def _render_driver_chart(drivers: list[dict[str, Any]]) -> alt.Chart:
    df_drv = build_driver_chart_df(drivers)
    return (
        alt.Chart(df_drv)
        .mark_bar(cornerRadiusEnd=3)
        .encode(
            x=alt.X("pct_pts:Q", title="Probability shift vs training baseline (percentage points)"),
            y=alt.Y("label:N", sort=alt.EncodingSortField(field="pct_pts", order="descending"), title=None),
            color=alt.Color(
                "effect:N",
                scale=alt.Scale(
                    domain=["Increases risk", "Reduces risk", "At baseline"],
                    range=["#B91C1C", "#0F766E", "#94A3B8"],
                ),
                legend=alt.Legend(title=None, orient="top"),
            ),
            tooltip=[
                alt.Tooltip("label:N", title="Input"),
                alt.Tooltip("input_display:N", title="Startup value"),
                alt.Tooltip("baseline_display:N", title="Baseline value"),
                alt.Tooltip("pct_pts:Q", title="Shift (pp)", format="+.2f"),
            ],
        )
        .properties(height=270)
    )


def _render_screener(client: DeadpoolApiClient, metadata: dict[str, Any]) -> None:
    presets: list[dict[str, Any]] = metadata.get("presets", [])
    providers: dict[str, Any] = metadata.get("llm_providers") or {
        "openrouter": {
            "id": "openrouter",
            "label": "OpenRouter (Free open-weight models)",
            "default_model": "openrouter/free",
            "models": ["openrouter/free", "google/gemma-4-31b-it:free"],
            "requires_key": True,
            "env_keys": ["OPENROUTER_API_KEY"],
        }
    }
    default_provider: str = metadata.get("default_llm_provider", "openrouter")
    _ensure_form_state(presets, providers=providers, default_provider=default_provider)

    st.markdown(
        '<div class="dp-header">'
        '<h1 class="dp-title">Early-Warning Startup Risk Screener</h1>'
        '<p class="dp-subtitle">Score closure probability from pre-outcome financial fundamentals and inspect local feature drivers against training medians.</p>'
        "</div>",
        unsafe_allow_html=True,
    )

    if presets:
        st.caption("Sample profiles")
        preset_cols = st.columns(len(presets))
        for idx, preset in enumerate(presets):
            with preset_cols[idx]:
                if st.button(preset["name"], key=f"preset_btn_{preset['id']}", width="stretch"):
                    _apply_preset_to_state(preset["payload"])
                    try:
                        st.session_state["last_prediction"] = client.predict(_current_form_payload(providers))
                    except ApiClientError as exc:
                        st.error(str(exc))

    # Auto-score on first load or when an older session lacks Section 2.5 advisory fields.
    cached_pred = st.session_state.get("last_prediction")
    if not cached_pred or not cached_pred.get("recommendations") or not cached_pred.get("advisory_summary"):
        try:
            st.session_state["last_prediction"] = client.predict(_current_form_payload(providers))
        except ApiClientError as exc:
            st.error(str(exc))

    left_col, right_col = st.columns([1.05, 1.15], gap="large")
    categories = metadata["categories"]

    with left_col:
        with st.form("startup_screener_form"):
            st.subheader("Startup profile")
            st.text_input("Company label (optional)", key="form_company_name", placeholder="e.g. Acme Robotics")

            c1, c2 = st.columns(2)
            with c1:
                st.selectbox("Sector / Domain", options=categories["Domain"], key="form_Domain")
                st.selectbox("Investor Tier", options=categories["Investor_Tier"], key="form_Investor_Tier")
            with c2:
                st.selectbox("Funding Stage", options=categories["Funding_Stage"], key="form_Funding_Stage")
                st.selectbox("AI Adoption Level", options=categories["AI_Adoption_Level"], key="form_AI_Adoption_Level")

            st.number_input("Founding Year", min_value=1950, max_value=2026, step=1, key="form_Founding_Year")

            st.subheader("Financials and 2023–2024 baseline")
            f1, f2 = st.columns(2)
            with f1:
                st.number_input(
                    "Total Funding ($M)",
                    min_value=0.0,
                    max_value=50000.0,
                    step=0.5,
                    format="%.2f",
                    key="form_Total_Funding",
                )
                st.number_input(
                    "Monthly Burn Rate ($M)",
                    min_value=0.0,
                    max_value=500.0,
                    step=0.05,
                    format="%.2f",
                    key="form_Monthly_Burn",
                )
                st.number_input(
                    "2023 Peak Headcount",
                    min_value=0,
                    max_value=100000,
                    step=1,
                    key="form_Peak_Headcount",
                )
            with f2:
                st.number_input(
                    "Revenue ARR ($M)",
                    min_value=0.0,
                    max_value=50000.0,
                    step=0.25,
                    format="%.2f",
                    key="form_Revenue_ARR",
                )
                st.number_input(
                    "2024 Runway (Months)",
                    min_value=0.0,
                    max_value=240.0,
                    step=0.5,
                    format="%.1f",
                    key="form_Runway",
                )

            submitted = st.form_submit_button("Score Closure Risk", type="primary", width="stretch")

        if submitted:
            try:
                st.session_state["last_prediction"] = client.predict(_current_form_payload(providers))
            except ApiClientError as exc:
                st.error(str(exc))

        with st.expander("Optional advisory options (Layoffs rule & Free AI phrasing)"):
            st.checkbox(
                "Evaluate optional 2024–2025 layoffs rule (advisory only; does not affect ML risk score)",
                key="form_use_layoffs_rule",
            )
            st.number_input(
                "Layoffs (2024–2025 headcount reduced)",
                min_value=0,
                max_value=50000,
                step=1,
                key="form_layoffs_count",
            )
            st.divider()
            st.checkbox(
                "Rephrase validated rules with free AI provider",
                key="form_rephrase_llm",
            )
            provider_ids = list(providers.keys())
            st.selectbox(
                "AI Provider",
                options=provider_ids,
                format_func=lambda pid: providers[pid]["label"],
                key="form_llm_provider",
                on_change=_on_provider_change,
                args=(providers,),
            )
            selected_pid = st.session_state.get("form_llm_provider", default_provider)
            selected_spec = providers.get(selected_pid, {})
            st.selectbox(
                "Model (choose or type any supported ID)",
                options=selected_spec.get("models", ["openrouter/free"]),
                accept_new_options=True,
                key="form_llm_model",
            )
            if selected_spec.get("requires_key", True):
                env_hint = ", ".join(selected_spec.get("env_keys", []))
                has_env_key = bool(_configured_provider_key(providers, selected_pid))
                st.text_input(
                    f"API key (optional; {'loaded from env/Secrets' if has_env_key else f'or set {env_hint}'})",
                    type="password",
                    key="form_llm_api_key",
                    placeholder="Loaded from .env / Secrets" if has_env_key else "Paste free API key...",
                )
            if st.button("Apply Advisory Options & Re-score", width="stretch"):
                try:
                    st.session_state["last_prediction"] = client.predict(_current_form_payload(providers))
                except ApiClientError as exc:
                    st.error(str(exc))

        with st.expander("Why 2024–2026 layoffs and headcount are excluded"):
            st.write(
                "Stage A's leakage audit found that `Layoffs_2024_2025` and `Current_Headcount_2026` "
                "overlap or follow startup closure. Excluding them reduces CV PR-AUC from 0.399 to 0.322 "
                "but ensures scores serve as genuine early warning rather than detecting active failure."
            )

    with right_col:
        pred: dict[str, Any] | None = st.session_state.get("last_prediction")
        if not pred:
            st.info("Fill in the startup fundamentals and click Score Closure Risk.")
            return

        tier = pred["risk_tier"]
        verdict_cls = {
            "Low": "dp-verdict-low",
            "Watchlist": "dp-verdict-watchlist",
            "High": "dp-verdict-high",
        }.get(tier, "dp-verdict-watchlist")

        verdict_title = (
            "Flagged for Early Warning"
            if pred["flagged"]
            else ("Watchlist — Near Alert Threshold" if tier == "Watchlist" else "Low Closure Risk")
        )
        company_prefix = f"{html.escape(pred['company_name'])} · " if pred.get("company_name") else ""

        st.markdown(
            f"""
            <div class="dp-verdict {verdict_cls}">
                <div class="dp-verdict-label">{company_prefix}{verdict_title}</div>
                <div class="dp-verdict-prob">{pred['closure_probability']:.1%}</div>
                <div class="dp-verdict-meta">
                    Calibrated closure probability vs {pred['threshold']:.1%} alert threshold
                    ({pred['relative_to_base_rate']:.2f}x the {pred['base_closure_rate']:.1%} dataset closure rate).
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown(
            f"""
            <div class="dp-stat-grid">
                <div class="dp-stat">
                    <div class="dp-stat-k">Alert decision</div>
                    <div class="dp-stat-v">{"Flagged" if pred["flagged"] else "Clear"}</div>
                </div>
                <div class="dp-stat">
                    <div class="dp-stat-k">Risk tier</div>
                    <div class="dp-stat-v">{html.escape(tier)}</div>
                </div>
                <div class="dp-stat">
                    <div class="dp-stat-k">Model calibration</div>
                    <div class="dp-stat-v">{html.escape(pred["calibration_method"].title())}</div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        for warn in pred.get("warnings", []):
            st.warning(warn)

        recs = pred.get("recommendations", [])
        triggered_recs = [r for r in recs if r["triggered"]]
        advisory_model = pred.get("advisory_model")
        advisory_provider = pred.get("advisory_provider")
        mode_label = (
            f"Rule-Based + {advisory_provider or 'AI'} ({advisory_model})"
            if pred.get("advisory_mode") == "rule_based_llm_rephrased" and advisory_model
            else "Rule-Based Advisory (Section 2.5)"
        )
        advisory_text = pred.get("advisory_summary") or (
            "No distress rules triggered." if not triggered_recs else "See triggered rules below."
        )
        st.caption(f"{mode_label} · Thresholds grounded in Stage A training data")
        if triggered_recs:
            st.warning(advisory_text)
        else:
            st.success(advisory_text)
        if pred.get("advisory_note"):
            st.info(pred["advisory_note"])

        tab_drivers, tab_advice, tab_ratios = st.tabs(
            ["Sensitivity Drivers", "Actionable Recommendations", "Engineered Ratios vs Median"]
        )
        with tab_drivers:
            st.caption(
                "How replacing each individual input with its training baseline shifts the calibrated closure probability."
            )
            chart = _render_driver_chart(pred["drivers"])
            st.altair_chart(chart, width="stretch", theme=None)

            driver_df = pd.DataFrame(pred["drivers"])[["label", "input_value", "baseline_value", "probability_delta"]].copy()
            driver_df["input_value"] = driver_df["input_value"].map(format_driver_value)
            driver_df["baseline_value"] = driver_df["baseline_value"].map(format_driver_value)
            driver_df["probability_delta"] = driver_df["probability_delta"].map(lambda x: f"{x * 100:+.2f} pp")
            driver_df.columns = ["Feature", "Input", "Baseline", "Risk Shift"]
            st.dataframe(driver_df, width="stretch", hide_index=True)

        with tab_advice:
            st.caption(
                "Deterministic financial rules decide which signals need attention; an optional LLM only rephrases validated advice."
            )
            rule_rows = []
            for r in recs:
                obs = f"{r['metric_value']:.4f}" if r["metric_value"] is not None else "Imputed (N/A)"
                rule_rows.append(
                    {
                        "Rule": str(r["rule_name"]),
                        "Status": "Triggered" if r["triggered"] else "Within threshold",
                        "Observed": obs,
                        "Threshold": f"{r['threshold_value']:.4f}",
                        "Recommendation": str(r["recommendation"]),
                        "Threshold Source": str(r["threshold_source"]),
                    }
                )
            if rule_rows:
                st.dataframe(pd.DataFrame(rule_rows), width="stretch", hide_index=True)
            else:
                st.info("Click Score Closure Risk to evaluate Section 2.5 financial rules.")

        with tab_ratios:
            medians = metadata["training_medians"]
            ratio_rows = []
            for key, val in pred["engineered_features"].items():
                med = medians.get(key)
                ratio_rows.append(
                    {
                        "Engineered Feature": RATIO_LABELS.get(key, key),
                        "Startup Value": f"{val:.3f}" if val is not None else "Imputed (N/A)",
                        "Training Median": f"{med:.3f}" if med is not None else "-",
                    }
                )
            st.dataframe(pd.DataFrame(ratio_rows), width="stretch", hide_index=True)


def _sample_portfolio_csv(metadata: dict[str, Any]) -> bytes:
    rows = [dict(p["payload"]) for p in metadata.get("presets", [])]
    rows.extend(
        [
            {
                "company_name": "Helios Climate Systems",
                "Domain": "ClimateTech",
                "Founding_Year": 2021,
                "Funding_Stage": "Series A",
                "Total_Funding_USD_Millions": 16.5,
                "Revenue_ARR_Millions": 4.2,
                "Monthly_Burn_Rate_Millions": 0.7,
                "Runway_Months_2024": 18.0,
                "Peak_Headcount_2023": 55,
                "Investor_Tier": "Corporate VC (e.g. Google Ventures)",
                "AI_Adoption_Level": "Medium",
            },
            {
                "company_name": "OrbitLink Space",
                "Domain": "SpaceTech",
                "Founding_Year": 2018,
                "Funding_Stage": "Series B",
                "Total_Funding_USD_Millions": 38.0,
                "Revenue_ARR_Millions": 9.5,
                "Monthly_Burn_Rate_Millions": 1.6,
                "Runway_Months_2024": 15.0,
                "Peak_Headcount_2023": 140,
                "Investor_Tier": "Tier 1 (e.g. Sequoia, a16z)",
                "AI_Adoption_Level": "High",
            },
        ]
    )
    return pd.DataFrame(rows).to_csv(index=False).encode("utf-8")


def _render_batch_portfolio(client: DeadpoolApiClient, metadata: dict[str, Any]) -> None:
    st.markdown(
        '<div class="dp-header">'
        '<h1 class="dp-title">Batch Portfolio Screening</h1>'
        '<p class="dp-subtitle">Upload a CSV of startups (up to 2,000 rows) to run bulk early-warning closure scoring via the FastAPI batch pipeline.</p>'
        "</div>",
        unsafe_allow_html=True,
    )

    c_info, c_dl = st.columns([2.2, 1.0], vertical_alignment="center")
    with c_info:
        st.caption(
            "Required CSV columns: `Domain`, `Founding_Year`, `Funding_Stage`, `Total_Funding_USD_Millions`, "
            "`Revenue_ARR_Millions`, `Monthly_Burn_Rate_Millions`, `Runway_Months_2024`, `Peak_Headcount_2023`, "
            "`Investor_Tier`. Optional: `company_name`, `AI_Adoption_Level`."
        )
    with c_dl:
        st.download_button(
            "Download Sample Portfolio CSV",
            data=_sample_portfolio_csv(metadata),
            file_name="deadpool_sample_portfolio.csv",
            mime="text/csv",
            width="stretch",
        )

    uploaded = st.file_uploader("Upload startup portfolio CSV", type=["csv"])
    if uploaded is not None:
        raw_bytes = uploaded.getvalue()
        try:
            source_df = pd.read_csv(io.BytesIO(raw_bytes))
            batch_res = client.predict_csv(uploaded.name, raw_bytes)
            st.session_state["last_batch_result"] = (source_df, batch_res)
        except Exception as exc:
            st.error(f"Batch scoring failed: {exc}")
            return

    if "last_batch_result" not in st.session_state:
        st.info("Upload a CSV file or download the sample portfolio CSV above to run a batch screening pass.")
        return

    source_df, batch_res = st.session_state["last_batch_result"]
    summary = batch_res["summary"]
    preds = batch_res["predictions"]

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Startups Screened", f"{summary['total']}")
    m2.metric("Flagged (≥ Alert Cutoff)", f"{summary['flagged_count']} ({summary['flagged_rate']:.1%})")
    m3.metric("Mean Closure Risk", f"{summary['mean_probability']:.1%}")
    m4.metric("Peak Startup Risk", f"{summary['max_probability']:.1%}")

    scored_df = source_df.copy().reset_index(drop=True)
    scored_df.insert(0, "Primary_Recommendation", [
        next((r["recommendation"] for r in p.get("recommendations", []) if r["triggered"]), "Within healthy baselines")
        for p in preds
    ])
    scored_df.insert(0, "Triggered_Rules", [
        sum(1 for r in p.get("recommendations", []) if r["triggered"]) for p in preds
    ])
    scored_df.insert(0, "Risk_Tier", [p["risk_tier"] for p in preds])
    scored_df.insert(0, "Flagged", [p["flagged"] for p in preds])
    scored_df.insert(0, "Closure_Probability", [p["closure_probability"] for p in preds])
    scored_df = scored_df.sort_values("Closure_Probability", ascending=False).reset_index(drop=True)

    ch1, ch2 = st.columns(2, gap="large")
    threshold = metadata["threshold"]
    with ch1:
        st.subheader("Portfolio risk distribution")
        hist = (
            alt.Chart(scored_df[["Closure_Probability"]])
            .mark_bar(color="#1D4ED8", cornerRadiusTopLeft=3, cornerRadiusTopRight=3)
            .encode(
                x=alt.X("Closure_Probability:Q", bin=alt.Bin(maxbins=16), title="Calibrated Closure Probability"),
                y=alt.Y("count()", title="Startup Count"),
                tooltip=[alt.Tooltip("count()", title="Startups")],
            )
        )
        rule = (
            alt.Chart(pd.DataFrame({"threshold": [threshold]}))
            .mark_rule(color="#B91C1C", strokeDash=[5, 4], strokeWidth=2)
            .encode(x="threshold:Q")
        )
        st.altair_chart((hist + rule).properties(height=250), width="stretch", theme=None)

    with ch2:
        st.subheader("Risk tiers across portfolio")
        tier_df = pd.DataFrame(
            [{"Risk Tier": k, "Count": v} for k, v in summary["tier_counts"].items()]
        )
        tier_chart = (
            alt.Chart(tier_df)
            .mark_bar(cornerRadiusEnd=3)
            .encode(
                x=alt.X("Risk Tier:N", sort=["Low", "Watchlist", "High"], title=None),
                y=alt.Y("Count:Q", title="Startups"),
                color=alt.Color(
                    "Risk Tier:N",
                    scale=alt.Scale(domain=["Low", "Watchlist", "High"], range=["#0F766E", "#B45309", "#B91C1C"]),
                    legend=None,
                ),
            )
            .properties(height=250)
        )
        st.altair_chart(tier_chart, width="stretch", theme=None)

    filter_choice = st.segmented_control(
        "Filter table",
        options=["All", "Flagged Only", "Watchlist", "Low"],
        default="All",
    )
    display_df = scored_df.copy()
    if filter_choice == "Flagged Only":
        display_df = display_df[display_df["Flagged"]]
    elif filter_choice in {"Watchlist", "Low"}:
        display_df = display_df[display_df["Risk_Tier"] == filter_choice]

    st.dataframe(display_df, width="stretch", hide_index=True)

    st.download_button(
        "Download Scored Portfolio CSV",
        data=scored_df.to_csv(index=False).encode("utf-8"),
        file_name="deadpool_scored_portfolio.csv",
        mime="text/csv",
    )


def _render_benchmarks(benchmarks: dict[str, Any], metadata: dict[str, Any]) -> None:
    st.markdown(
        '<div class="dp-header">'
        '<h1 class="dp-title">Stage A Benchmark & Timing Audit</h1>'
        '<p class="dp-subtitle">Verified cross-validation, threshold tuning, calibration, and post-outcome leakage evidence exported from Stage A.</p>'
        "</div>",
        unsafe_allow_html=True,
    )

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Champion Model", metadata["champion_model"])
    k2.metric("Calibration", f"{metadata['calibration_method'].title()} (Brier 0.154)")
    k3.metric("Alert Threshold", f"{metadata['threshold']:.3f}")
    k4.metric("Precision Floor", f"{metadata['precision_floor']:.0%}")

    tuned_df = pd.DataFrame(benchmarks["threshold_tuning"])
    cv_df = pd.DataFrame(benchmarks["cv_benchmark"])
    timing_df = pd.DataFrame(benchmarks["timing_risk_test"])
    phase_df = pd.DataFrame(benchmarks["phase1_vs_phase2"])
    audit_df = pd.DataFrame(benchmarks["leakage_timing_audit"])

    c1, c2 = st.columns(2, gap="large")
    with c1:
        st.subheader("OOF recall at ≥ 30% precision")
        if not tuned_df.empty:
            tuned_df["is_champ"] = tuned_df["Model"] == metadata["champion_model"]
            chart_recall = (
                alt.Chart(tuned_df)
                .mark_bar(cornerRadiusEnd=3)
                .encode(
                    x=alt.X("recall:Q", title="Recall on Closed"),
                    y=alt.Y("Model:N", sort="-x", title=None),
                    color=alt.Color(
                        "is_champ:N",
                        scale=alt.Scale(domain=[True, False], range=["#1D4ED8", "#94A3B8"]),
                        legend=None,
                    ),
                    tooltip=[
                        alt.Tooltip("Model:N"),
                        alt.Tooltip("recall:Q", format=".3f", title="Recall"),
                        alt.Tooltip("precision:Q", format=".3f", title="Precision"),
                        alt.Tooltip("PR-AUC:Q", format=".3f"),
                    ],
                )
                .properties(height=250)
            )
            st.altair_chart(chart_recall, width="stretch", theme=None)

    with c2:
        st.subheader("Top Random Forest feature importances")
        imp_df = pd.DataFrame(metadata["feature_importances"]).head(10)
        if not imp_df.empty:
            chart_imp = (
                alt.Chart(imp_df)
                .mark_bar(color="#1D4ED8", cornerRadiusEnd=3)
                .encode(
                    x=alt.X("importance:Q", title="Mean Gini Importance (5-Fold Ensemble)"),
                    y=alt.Y("feature:N", sort="-x", title=None),
                    tooltip=[
                        alt.Tooltip("feature:N", title="Feature"),
                        alt.Tooltip("importance:Q", format=".4f"),
                    ],
                )
                .properties(height=250)
            )
            st.altair_chart(chart_imp, width="stretch", theme=None)

    t1, t2 = st.tabs(["CV & Phase Comparison", "Timing-Risk & Leakage Audit"])
    with t1:
        st.markdown("**Stratified 5-fold CV benchmark (default 0.50 cutoff)**")
        st.dataframe(cv_df, width="stretch", hide_index=True)

        st.markdown("**Held-out test comparison: Phase 1 (with layoff leakage) vs Phase 2 Champion**")
        st.dataframe(phase_df, width="stretch", hide_index=True)

    with t2:
        st.markdown("**Timing-risk sensitivity test (same Random Forest folds)**")
        st.dataframe(timing_df, width="stretch", hide_index=True)

        st.markdown("**Column-by-column timing & leakage audit**")
        st.dataframe(audit_df, width="stretch", hide_index=True)


def main() -> None:
    workspace, mode_key, client, health_info = _render_sidebar(_configured_api_url())
    if health_info is None or client is None:
        st.warning("Connect the FastAPI backend to score startups and inspect Stage A benchmarks.")
        return

    try:
        metadata = fetch_metadata(mode_key, client)
        benchmarks = fetch_benchmarks(mode_key, client)
    except ApiClientError as exc:
        st.error(f"Failed loading metadata from API: {exc}")
        return

    if workspace == "Startup Risk Screener":
        _render_screener(client, metadata)
    elif workspace == "Batch Portfolio":
        _render_batch_portfolio(client, metadata)
    else:
        _render_benchmarks(benchmarks, metadata)


if __name__ == "__main__":
    main()
