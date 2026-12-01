"""Model loading, inference, local driver analysis, and Stage A benchmark reporting."""

from __future__ import annotations

import io
import math
import os
import sys
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from pydantic import ValidationError
import sklearn

from deadpool.config import SRC_DIR, Settings, get_settings
from deadpool.portable_model import PortableChampionPipeline
from deadpool.recommendations import (
    DEFAULT_HF_MODEL,
    DEFAULT_LLM_PROVIDER,
    HF_OPEN_SOURCE_MODELS,
    derive_training_thresholds,
    evaluate_rule_based_recommendations,
    get_public_provider_catalog,
    rephrase_with_llm,
)
from deadpool.schemas import (
    BatchPredictionResponse,
    BatchSummary,
    BenchmarksResponse,
    DriverContribution,
    MetadataResponse,
    PredictionResponse,
    StartupInput,
)

# Ensure Stage A's top-level `deadpool_features` module is importable before joblib unpickling.
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from deadpool_features import add_features  # noqa: E402

SAFE_INPUT_COLUMNS: list[str] = [
    "Domain",
    "Founding_Year",
    "Funding_Stage",
    "Total_Funding_USD_Millions",
    "Revenue_ARR_Millions",
    "Monthly_Burn_Rate_Millions",
    "Runway_Months_2024",
    "Peak_Headcount_2023",
    "Investor_Tier",
    "AI_Adoption_Level",
]

EXCLUDED_TIMING_COLUMNS: list[str] = [
    "Layoffs_2024_2025",
    "Current_Headcount_2026",
]

FEATURE_LABELS: dict[str, str] = {
    "Domain": "Sector / Domain",
    "Founding_Year": "Founding Year",
    "Funding_Stage": "Funding Stage",
    "Total_Funding_USD_Millions": "Total Funding ($M)",
    "Revenue_ARR_Millions": "Annual Revenue ARR ($M)",
    "Monthly_Burn_Rate_Millions": "Monthly Burn Rate ($M)",
    "Runway_Months_2024": "2024 Runway (Months)",
    "Peak_Headcount_2023": "2023 Peak Headcount",
    "Investor_Tier": "Investor Tier",
    "AI_Adoption_Level": "AI Adoption Level",
}

STAGE_ORDER = ["Seed", "Series A", "Series B", "Series C+", "Pre-IPO", "Post-IPO"]
TIER_ORDER = [
    "Bootstrapped",
    "Tier 3 (Angel/Seed)",
    "Tier 2 (Mid-size VC)",
    "Tier 1 (e.g. Sequoia, a16z)",
    "Corporate VC (e.g. Google Ventures)",
]
AI_ORDER = ["High", "Medium", "Low", "Unknown"]

DEFAULT_CATEGORICAL_BASELINES: dict[str, str] = {
    "Domain": "Generative AI",
    "Funding_Stage": "Series A",
    "Investor_Tier": "Tier 2 (Mid-size VC)",
    "AI_Adoption_Level": "Medium",
}

SAMPLE_PRESETS: list[dict[str, Any]] = [
    {
        "id": "healthy_series_b",
        "name": "Resilient Series B FinTech",
        "description": "Strong ARR, 24 months runway, Tier 1 backing.",
        "payload": {
            "company_name": "LedgerFlow Financial",
            "Domain": "FinTech",
            "Founding_Year": 2019,
            "Funding_Stage": "Series B",
            "Total_Funding_USD_Millions": 45.0,
            "Revenue_ARR_Millions": 18.0,
            "Monthly_Burn_Rate_Millions": 1.2,
            "Runway_Months_2024": 24.0,
            "Peak_Headcount_2023": 110,
            "Investor_Tier": "Tier 1 (e.g. Sequoia, a16z)",
            "AI_Adoption_Level": "High",
        },
    },
    {
        "id": "watchlist_genai",
        "name": "Watchlist Series A GenAI",
        "description": "Near-median fundamentals sitting just below the 0.210 flag line.",
        "payload": {
            "company_name": "PromptCraft Labs",
            "Domain": "Generative AI",
            "Founding_Year": 2020,
            "Funding_Stage": "Series A",
            "Total_Funding_USD_Millions": 8.41,
            "Revenue_ARR_Millions": 4.84,
            "Monthly_Burn_Rate_Millions": 0.72,
            "Runway_Months_2024": 10.6,
            "Peak_Headcount_2023": 48,
            "Investor_Tier": "Tier 2 (Mid-size VC)",
            "AI_Adoption_Level": "Medium",
        },
    },
    {
        "id": "elevated_fintech",
        "name": "Strained Series A FinTech",
        "description": "Rising cash burn (8.5 mo runway), flagged above the 0.210 threshold.",
        "payload": {
            "company_name": "PayGrid Systems",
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
        },
    },
    {
        "id": "distressed_web3",
        "name": "High-Risk Web3 Seed",
        "description": "High-attrition sector, minimal revenue, 3.5 months of runway.",
        "payload": {
            "company_name": "ChainVault Protocol",
            "Domain": "Web3/Crypto",
            "Founding_Year": 2021,
            "Funding_Stage": "Seed",
            "Total_Funding_USD_Millions": 2.0,
            "Revenue_ARR_Millions": 0.1,
            "Monthly_Burn_Rate_Millions": 0.55,
            "Runway_Months_2024": 3.5,
            "Peak_Headcount_2023": 32,
            "Investor_Tier": "Tier 3 (Angel/Seed)",
            "AI_Adoption_Level": "Low",
        },
    },
]


def _order_categories(values: list[str], preferred_order: list[str] | None = None) -> list[str]:
    if not preferred_order:
        return sorted(values)
    rank = {val: idx for idx, val in enumerate(preferred_order)}
    return sorted(values, key=lambda v: (rank.get(v, len(rank)), v))


def _clean_float(val: Any) -> float | None:
    if val is None:
        return None
    f = float(val)
    return None if math.isnan(f) or math.isinf(f) else round(f, 6)


def _classify_tier(prob: float, threshold: float) -> str:
    if prob >= threshold:
        return "High"
    if prob >= max(0.0, threshold - 0.05):
        return "Watchlist"
    return "Low"


class DeadpoolModelService:
    """Loads the Stage A champion pipeline and performs validated inference & diagnostics."""

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()
        self._load_artifacts()

    def _load_artifacts(self) -> None:
        use_joblib = os.getenv("DEADPOOL_USE_JOBLIB", "").strip() == "1"
        has_portable = (
            self.settings.portable_npz_path.exists()
            and self.settings.portable_json_path.exists()
        )
        if has_portable and not use_joblib:
            portable = PortableChampionPipeline.load(
                self.settings.portable_npz_path,
                self.settings.portable_json_path,
            )
            self.pipeline = portable
            self.config = portable.metadata
            self._init_common_config()
            self._extract_portable_metadata(portable)
            self.benchmarks = self._load_benchmarks()
            return

        if not self.settings.champion_config_path.exists():
            raise FileNotFoundError(f"Champion config not found: {self.settings.champion_config_path}")
        if not self.settings.champion_pipeline_path.exists():
            raise FileNotFoundError(f"Champion pipeline not found: {self.settings.champion_pipeline_path}")

        self.config = joblib.load(self.settings.champion_config_path)
        self.pipeline = joblib.load(self.settings.champion_pipeline_path)

        # Avoid thread-pool overhead on small real-time inference calls.
        for cc in getattr(self.pipeline, "calibrated_classifiers_", []):
            model = cc.estimator.named_steps.get("model")
            if hasattr(model, "n_jobs"):
                model.n_jobs = 1

        self._init_common_config()
        self._extract_pipeline_metadata()
        self.benchmarks = self._load_benchmarks()

    def _init_common_config(self) -> None:
        self.champion_name = str(self.config["champion"])
        self.calibration_method = str(self.config["calibration"])
        self.threshold = float(self.config["threshold"])
        self.precision_floor = float(self.config["precision_floor"])
        self.num_features = list(self.config["num_features"])
        self.cat_features = list(self.config["cat_features"])

    def _finalize_metadata(
        self,
        raw_cats: dict[str, list[str]],
        mean_medians: np.ndarray,
        mean_caps: np.ndarray,
        mean_means: np.ndarray,
        mean_stds: np.ndarray,
        mean_imps: np.ndarray,
        ohe_names: list[str],
    ) -> None:
        self.categories = {
            "Domain": _order_categories(raw_cats["Domain"]),
            "Funding_Stage": _order_categories(raw_cats["Funding_Stage"], STAGE_ORDER),
            "Investor_Tier": _order_categories(raw_cats["Investor_Tier"], TIER_ORDER),
            "AI_Adoption_Level": _order_categories(raw_cats["AI_Adoption_Level"], AI_ORDER),
        }
        self.training_medians = {col: float(val) for col, val in zip(self.num_features, mean_medians)}
        self.winsorizer_caps = {col: float(val) for col, val in zip(self.num_features, mean_caps)}
        self.training_means = {col: float(val) for col, val in zip(self.num_features, mean_means)}
        self.training_stds = {col: float(val) for col, val in zip(self.num_features, mean_stds)}
        self.rule_thresholds = derive_training_thresholds(
            self.training_medians,
            self.training_means,
            self.training_stds,
        )

        all_feature_names = self.num_features + ohe_names
        self.feature_importances = [
            {"feature": name, "importance": round(float(imp), 6)}
            for name, imp in sorted(zip(all_feature_names, mean_imps), key=lambda item: item[1], reverse=True)
        ]

        self.numeric_baselines = {
            "Founding_Year": round(2026 - self.training_medians["Company_Age"]),
            "Total_Funding_USD_Millions": round(self.training_medians["Total_Funding_USD_Millions"], 4),
            "Revenue_ARR_Millions": round(self.training_medians["Revenue_ARR_Millions"], 4),
            "Monthly_Burn_Rate_Millions": round(self.training_medians["Monthly_Burn_Rate_Millions"], 4),
            "Runway_Months_2024": round(self.training_medians["Runway_Months_2024"], 4),
            "Peak_Headcount_2023": round(self.training_medians["Peak_Headcount_2023"]),
        }

    def _extract_portable_metadata(self, portable: PortableChampionPipeline) -> None:
        self._finalize_metadata(
            raw_cats=portable.categories,
            mean_medians=np.mean(portable.num_medians, axis=0),
            mean_caps=np.mean(portable.num_caps, axis=0),
            mean_means=np.mean(portable.num_mean, axis=0),
            mean_stds=np.mean(portable.num_scale, axis=0),
            mean_imps=portable.feature_importances_,
            ohe_names=portable.ohe_feature_names,
        )

    def _extract_pipeline_metadata(self) -> None:
        fold_medians = []
        fold_caps = []
        fold_means = []
        fold_stds = []
        fold_imps = []
        raw_cats: dict[str, list[str]] = {}
        ohe_names: list[str] = []

        for idx, cc in enumerate(self.pipeline.calibrated_classifiers_):
            prep = cc.estimator.named_steps["prep"]
            num_pipe = prep.named_transformers_["num"]
            cat_pipe = prep.named_transformers_["cat"]
            fold_medians.append(np.asarray(num_pipe.named_steps["fill"].statistics_, dtype=float))
            fold_caps.append(np.asarray(num_pipe.named_steps["cap"].caps_, dtype=float))
            fold_means.append(np.asarray(num_pipe.named_steps["scale"].mean_, dtype=float))
            fold_stds.append(np.asarray(num_pipe.named_steps["scale"].scale_, dtype=float))
            fold_imps.append(np.asarray(cc.estimator.named_steps["model"].feature_importances_, dtype=float))

            if idx == 0:
                ohe = cat_pipe.named_steps["onehot"]
                ohe_names = [str(x) for x in ohe.get_feature_names_out(self.cat_features)]
                raw_cats = {col: [str(v) for v in cats] for col, cats in zip(self.cat_features, ohe.categories_)}

        self._finalize_metadata(
            raw_cats=raw_cats,
            mean_medians=np.mean(fold_medians, axis=0),
            mean_caps=np.mean(fold_caps, axis=0),
            mean_means=np.mean(fold_means, axis=0),
            mean_stds=np.mean(fold_stds, axis=0),
            mean_imps=np.mean(fold_imps, axis=0),
            ohe_names=ohe_names,
        )

    def _load_benchmarks(self) -> BenchmarksResponse:
        report_files = {
            "cv_benchmark": "cv_benchmark.csv",
            "threshold_tuning": "threshold_tuning.csv",
            "timing_risk_test": "timing_risk_test.csv",
            "leakage_timing_audit": "leakage_timing_audit.csv",
            "phase1_vs_phase2": "phase1_vs_phase2.csv",
        }
        loaded: dict[str, list[dict[str, Any]]] = {}
        for key, filename in report_files.items():
            path = self.settings.reports_dir / filename
            if not path.exists():
                loaded[key] = []
                continue
            df = pd.read_csv(path)
            if df.columns[0].startswith("Unnamed"):
                df = df.rename(columns={df.columns[0]: "Model" if key == "cv_benchmark" else "Variant"})
            df = df.where(pd.notnull(df), None)
            loaded[key] = df.to_dict(orient="records")
        return BenchmarksResponse(**loaded)

    def get_metadata(self) -> MetadataResponse:
        return MetadataResponse(
            champion_model=self.champion_name,
            calibration_method=self.calibration_method,
            threshold=self.threshold,
            precision_floor=self.precision_floor,
            base_closure_rate=self.settings.dataset_base_closure_rate,
            safe_input_columns=SAFE_INPUT_COLUMNS,
            excluded_timing_columns=EXCLUDED_TIMING_COLUMNS,
            num_features=self.num_features,
            cat_features=self.cat_features,
            categories=self.categories,
            training_medians={k: round(v, 4) for k, v in self.training_medians.items()},
            winsorizer_caps={k: round(v, 4) for k, v in self.winsorizer_caps.items()},
            rule_thresholds=self.rule_thresholds,
            llm_providers=get_public_provider_catalog(),
            default_llm_provider=DEFAULT_LLM_PROVIDER,
            hf_open_source_models=HF_OPEN_SOURCE_MODELS,
            default_hf_model=DEFAULT_HF_MODEL,
            feature_importances=self.feature_importances,
            presets=SAMPLE_PRESETS,
        )

    def _collect_warnings(self, item: StartupInput) -> list[str]:
        warnings: list[str] = []
        if item.Layoffs_2024_2025 is not None or item.Current_Headcount_2026 is not None:
            warnings.append(
                "Layoffs_2024_2025 and Current_Headcount_2026 were ignored by the timing-safe main model."
            )
        if item.Monthly_Burn_Rate_Millions == 0:
            warnings.append(
                "Monthly_Burn_Rate_Millions is 0; burn ratios fell back to training medians via imputation."
            )
        if item.Peak_Headcount_2023 == 0:
            warnings.append(
                "Peak_Headcount_2023 is 0; per-employee ratios fell back to training medians via imputation."
            )
        for cat_col in self.cat_features:
            val = getattr(item, cat_col)
            if val not in self.categories.get(cat_col, []):
                warnings.append(
                    f"Unseen category '{val}' for {cat_col}; handled as unknown by OneHotEncoder."
                )
        return warnings

    def _to_raw_row(self, item: StartupInput) -> dict[str, Any]:
        return {col: getattr(item, col) for col in SAFE_INPUT_COLUMNS}

    def _compute_drivers(self, raw_row: dict[str, Any], base_prob: float) -> list[DriverContribution]:
        baselines: dict[str, Any] = {**self.numeric_baselines, **DEFAULT_CATEGORICAL_BASELINES}
        perturbed_rows: list[dict[str, Any]] = []
        varied_cols: list[str] = []

        for col in SAFE_INPUT_COLUMNS:
            baseline_val = baselines[col]
            if raw_row[col] == baseline_val:
                continue
            modified = dict(raw_row)
            modified[col] = baseline_val
            perturbed_rows.append(modified)
            varied_cols.append(col)

        deltas: dict[str, float] = {}
        if perturbed_rows:
            perturbed_probs = self.pipeline.predict_proba(pd.DataFrame(perturbed_rows))[:, 1]
            for col, p_alt in zip(varied_cols, perturbed_probs):
                deltas[col] = float(base_prob - p_alt)

        drivers: list[DriverContribution] = []
        for col in SAFE_INPUT_COLUMNS:
            delta = deltas.get(col, 0.0)
            if delta > 1e-4:
                direction = "increases_risk"
            elif delta < -1e-4:
                direction = "reduces_risk"
            else:
                direction = "neutral"

            drivers.append(
                DriverContribution(
                    feature=col,
                    label=FEATURE_LABELS.get(col, col),
                    input_value=raw_row[col],
                    baseline_value=baselines[col],
                    probability_delta=round(delta, 6),
                    direction=direction,
                )
            )

        drivers.sort(key=lambda d: abs(d.probability_delta), reverse=True)
        return drivers

    def predict_one(self, item: StartupInput) -> PredictionResponse:
        raw_row = self._to_raw_row(item)
        df_raw = pd.DataFrame([raw_row])
        prob = float(self.pipeline.predict_proba(df_raw)[:, 1][0])

        engineered_df = add_features(df_raw)
        engineered_keys = [
            "Funding_Efficiency",
            "Funding_to_Burn",
            "Burn_Funding_Ratio",
            "Revenue_to_Burn",
            "Revenue_per_Employee",
            "Funding_per_Employee",
            "Burn_per_Employee",
            "Company_Age",
        ]
        engineered = {k: _clean_float(engineered_df.iloc[0][k]) for k in engineered_keys}
        drivers = self._compute_drivers(raw_row, prob)
        warnings = self._collect_warnings(item)

        return self._build_prediction_response(
            item=item,
            prob=prob,
            engineered=engineered,
            drivers=drivers,
            warnings=warnings,
        )

    def predict_batch(self, items: list[StartupInput], include_drivers: bool = False) -> BatchPredictionResponse:
        raw_rows = [self._to_raw_row(item) for item in items]
        df_raw = pd.DataFrame(raw_rows)
        probs = self.pipeline.predict_proba(df_raw)[:, 1]
        engineered_df = add_features(df_raw)
        engineered_keys = [
            "Funding_Efficiency",
            "Funding_to_Burn",
            "Burn_Funding_Ratio",
            "Revenue_to_Burn",
            "Revenue_per_Employee",
            "Funding_per_Employee",
            "Burn_per_Employee",
            "Company_Age",
        ]

        predictions: list[PredictionResponse] = []
        tier_counts = {"Low": 0, "Watchlist": 0, "High": 0}
        for idx, (item, raw_row, prob) in enumerate(zip(items, raw_rows, probs)):
            prob_f = float(prob)
            engineered = {k: _clean_float(engineered_df.iloc[idx][k]) for k in engineered_keys}
            drivers = self._compute_drivers(raw_row, prob_f) if include_drivers else []
            warnings = self._collect_warnings(item)
            resp = self._build_prediction_response(
                item=item,
                prob=prob_f,
                engineered=engineered,
                drivers=drivers,
                warnings=warnings,
            )
            tier_counts[resp.risk_tier] += 1
            predictions.append(resp)

        total = len(predictions)
        flagged_count = sum(1 for p in predictions if p.flagged)
        mean_prob = float(np.mean(probs)) if total else 0.0
        max_prob = float(np.max(probs)) if total else 0.0

        summary = BatchSummary(
            total=total,
            flagged_count=flagged_count,
            flagged_rate=round(flagged_count / total, 6) if total else 0.0,
            mean_probability=round(mean_prob, 6),
            max_probability=round(max_prob, 6),
            tier_counts=tier_counts,
        )
        return BatchPredictionResponse(summary=summary, predictions=predictions)

    def _build_prediction_response(
        self,
        item: StartupInput,
        prob: float,
        engineered: dict[str, float | None],
        drivers: list[DriverContribution],
        warnings: list[str],
    ) -> PredictionResponse:
        tier = _classify_tier(prob, self.threshold)
        base_rate = self.settings.dataset_base_closure_rate
        recommendations, advisory_summary = evaluate_rule_based_recommendations(
            item=item,
            engineered=engineered,
            rule_thresholds=self.rule_thresholds,
        )
        advisory_mode = "rule_based"
        advisory_provider = None
        advisory_model = None
        advisory_note = None
        if item.rephrase_with_llm:
            triggered = [r for r in recommendations if r.triggered]
            advisory_summary, advisory_mode, advisory_provider, advisory_model, advisory_note = rephrase_with_llm(
                closure_probability=prob,
                risk_tier=tier,
                triggered_items=triggered,
                fallback_summary=advisory_summary,
                llm_provider=item.llm_provider,
                llm_model=item.llm_model,
                llm_api_key=item.llm_api_key,
                hf_token=item.hf_token,
            )

        return PredictionResponse(
            company_name=item.company_name,
            closure_probability=round(prob, 6),
            threshold=round(self.threshold, 6),
            flagged=prob >= self.threshold,
            risk_tier=tier,
            base_closure_rate=base_rate,
            relative_to_base_rate=round(prob / base_rate, 3),
            model_name=self.champion_name,
            calibration_method=self.calibration_method,
            engineered_features=engineered,
            drivers=drivers,
            recommendations=recommendations,
            advisory_summary=advisory_summary,
            advisory_mode=advisory_mode,
            advisory_provider=advisory_provider,
            advisory_model=advisory_model,
            advisory_note=advisory_note,
            warnings=warnings,
        )

    @staticmethod
    def sklearn_version() -> str:
        return sklearn.__version__


class CsvInputError(ValueError):
    """Validation error raised when parsing uploaded CSV portfolios."""

    def __init__(self, status_code: int, detail: Any) -> None:
        super().__init__(str(detail))
        self.status_code = status_code
        self.detail = detail


def parse_csv_upload(raw_bytes: bytes, filename: str | None) -> list[StartupInput]:
    """Validate an uploaded CSV file and return parsed StartupInput records."""
    if not filename or not filename.lower().endswith(".csv"):
        raise CsvInputError(400, "Please upload a valid .csv file.")
    if not raw_bytes.strip():
        raise CsvInputError(400, "Uploaded CSV file is empty.")

    try:
        df = pd.read_csv(io.BytesIO(raw_bytes))
    except Exception as exc:
        raise CsvInputError(400, f"Could not parse CSV: {exc}") from exc

    if df.empty:
        raise CsvInputError(400, "Uploaded CSV has no rows.")

    missing_cols = [col for col in SAFE_INPUT_COLUMNS if col != "AI_Adoption_Level" and col not in df.columns]
    if missing_cols:
        raise CsvInputError(422, f"CSV is missing required columns: {', '.join(missing_cols)}")

    if "AI_Adoption_Level" in df.columns:
        df["AI_Adoption_Level"] = df["AI_Adoption_Level"].fillna("Unknown")

    records: list[dict[str, Any]] = df.where(pd.notnull(df), None).to_dict(orient="records")
    if len(records) > 2000:
        raise CsvInputError(422, f"CSV contains {len(records)} rows; maximum supported per request is 2000.")

    items: list[StartupInput] = []
    row_errors: list[str] = []
    for idx, rec in enumerate(records, start=1):
        if rec.get("AI_Adoption_Level") is None:
            rec["AI_Adoption_Level"] = "Unknown"
        if rec.get("company_name") is None and rec.get("Company_ID") is not None:
            rec["company_name"] = str(rec["Company_ID"])
        try:
            items.append(StartupInput.model_validate(rec))
        except ValidationError as exc:
            first_err = exc.errors()[0]
            loc = ".".join(str(x) for x in first_err.get("loc", []))
            row_errors.append(f"Row {idx} ({loc}): {first_err.get('msg')}")
            if len(row_errors) >= 5:
                break

    if row_errors:
        raise CsvInputError(422, {"validation_errors": row_errors})

    return items
