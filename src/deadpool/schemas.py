"""Pydantic schemas for the Deadpool AI FastAPI service."""

from __future__ import annotations

from typing import Any, Literal, Optional
from pydantic import BaseModel, ConfigDict, Field


class StartupInput(BaseModel):
    """Timing-safe startup profile and financial features for closure risk scoring."""

    model_config = ConfigDict(populate_by_name=True, extra="ignore")

    company_name: Optional[str] = Field(
        default=None,
        description="Optional label carried into the response for display; never used by the model.",
    )
    Domain: str = Field(..., min_length=1, description="Primary startup sector.")
    Founding_Year: int = Field(..., ge=1950, le=2026, description="Year the startup was founded.")
    Funding_Stage: str = Field(..., min_length=1, description="Current funding stage.")
    Total_Funding_USD_Millions: float = Field(..., ge=0.0, description="Cumulative funding raised in USD millions.")
    Revenue_ARR_Millions: float = Field(..., ge=0.0, description="Annual recurring revenue in USD millions.")
    Monthly_Burn_Rate_Millions: float = Field(..., ge=0.0, description="Monthly cash burn in USD millions.")
    Runway_Months_2024: float = Field(..., ge=0.0, description="Estimated runway in months as of 2024.")
    Peak_Headcount_2023: int = Field(..., ge=0, description="Peak headcount in 2023 (pre-outcome baseline).")
    Investor_Tier: str = Field(..., min_length=1, description="Lead investor tier.")
    AI_Adoption_Level: str = Field(
        default="Unknown",
        min_length=1,
        description="Operational AI adoption tier.",
    )
    # Optional timing-risk columns accepted for compatibility with raw 12-column rows, never used by main model.
    Layoffs_2024_2025: Optional[float] = Field(
        default=None,
        ge=0.0,
        description="Excluded from main model predictions due to post-outcome timing audit.",
    )
    Current_Headcount_2026: Optional[float] = Field(
        default=None,
        ge=0.0,
        description="Excluded from main model predictions due to post-outcome timing audit.",
    )
    rephrase_with_llm: bool = Field(
        default=False,
        description="Optional flag to rephrase validated rule-based advice via a free OpenAI-compatible AI provider.",
    )
    llm_provider: Optional[str] = Field(
        default=None,
        description="Provider ID: openrouter, groq, gemini, huggingface, or ollama.",
    )
    llm_model: Optional[str] = Field(
        default=None,
        description="Optional model ID for the chosen provider (e.g. openrouter/free, openai/gpt-oss-20b).",
    )
    llm_api_key: Optional[str] = Field(
        default=None,
        repr=False,
        description="Optional API key for the chosen provider; falls back to env vars when omitted.",
    )
    hf_token: Optional[str] = Field(
        default=None,
        repr=False,
        description="Deprecated alias for llm_api_key when using Hugging Face.",
    )


class DriverContribution(BaseModel):
    """Local sensitivity of calibrated closure probability when replacing one input with baseline."""

    feature: str
    label: str
    input_value: Any
    baseline_value: Any
    probability_delta: float = Field(
        ...,
        description="Predicted probability minus baseline-substituted probability (positive increases risk).",
    )
    direction: Literal["increases_risk", "reduces_risk", "neutral"]


class RecommendationItem(BaseModel):
    """Deterministic Section 2.5 rule evaluation and validated action guidance."""

    rule_id: str
    rule_name: str
    triggered: bool
    metric_name: str
    metric_value: Optional[float] = None
    threshold_value: float
    threshold_source: str
    recommendation: str
    severity: Literal["high", "medium", "ok"]


class PredictionResponse(BaseModel):
    """Single-startup closure risk prediction and diagnostic breakdown."""

    company_name: Optional[str] = None
    closure_probability: float = Field(..., ge=0.0, le=1.0)
    threshold: float = Field(..., ge=0.0, le=1.0)
    flagged: bool
    risk_tier: Literal["Low", "Watchlist", "High"]
    base_closure_rate: float
    relative_to_base_rate: float
    model_name: str
    calibration_method: str
    engineered_features: dict[str, Optional[float]]
    drivers: list[DriverContribution]
    recommendations: list[RecommendationItem] = Field(default_factory=list)
    advisory_summary: str = ""
    advisory_mode: Literal["rule_based", "rule_based_llm_rephrased"] = "rule_based"
    advisory_provider: Optional[str] = None
    advisory_model: Optional[str] = None
    advisory_note: Optional[str] = None
    warnings: list[str] = Field(default_factory=list)


class BatchPredictionRequest(BaseModel):
    """JSON batch scoring payload."""

    items: list[StartupInput] = Field(..., min_length=1, max_length=2000)


class BatchSummary(BaseModel):
    """Portfolio-level statistics for a batch prediction call."""

    total: int
    flagged_count: int
    flagged_rate: float
    mean_probability: float
    max_probability: float
    tier_counts: dict[str, int]


class BatchPredictionResponse(BaseModel):
    """Batch prediction results and portfolio summary."""

    summary: BatchSummary
    predictions: list[PredictionResponse]


class HealthResponse(BaseModel):
    """Service health and loaded artifact metadata."""

    status: Literal["ok"]
    champion_model: str
    calibration_method: str
    threshold: float
    precision_floor: float
    base_closure_rate: float
    sklearn_version: str


class MetadataResponse(BaseModel):
    """Model schema, training baselines, categories, and presets."""

    champion_model: str
    calibration_method: str
    threshold: float
    precision_floor: float
    base_closure_rate: float
    safe_input_columns: list[str]
    excluded_timing_columns: list[str]
    num_features: list[str]
    cat_features: list[str]
    categories: dict[str, list[str]]
    training_medians: dict[str, float]
    winsorizer_caps: dict[str, float]
    rule_thresholds: dict[str, dict[str, Any]]
    llm_providers: dict[str, dict[str, Any]]
    default_llm_provider: str
    hf_open_source_models: list[str]
    default_hf_model: str
    feature_importances: list[dict[str, Any]]
    presets: list[dict[str, Any]]


class BenchmarksResponse(BaseModel):
    """Stage A benchmark tables and timing-audit findings."""

    cv_benchmark: list[dict[str, Any]]
    threshold_tuning: list[dict[str, Any]]
    timing_risk_test: list[dict[str, Any]]
    leakage_timing_audit: list[dict[str, Any]]
    phase1_vs_phase2: list[dict[str, Any]]
