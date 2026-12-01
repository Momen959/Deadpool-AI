"""Unit tests for Stage A feature engineering and Winsorizer transformers."""

import numpy as np
import pandas as pd

from deadpool_features import Winsorizer, add_features


def test_add_features_computes_safe_ratios_without_timing_cols():
    df = pd.DataFrame(
        [
            {
                "Founding_Year": 2020,
                "Total_Funding_USD_Millions": 9.0,
                "Revenue_ARR_Millions": 5.0,
                "Monthly_Burn_Rate_Millions": 0.5,
                "Peak_Headcount_2023": 50,
            }
        ]
    )
    out = add_features(df)
    assert out.loc[0, "Funding_Efficiency"] == 0.5
    assert out.loc[0, "Funding_to_Burn"] == 18.0
    assert np.isclose(out.loc[0, "Burn_Funding_Ratio"], 0.05)
    assert np.isclose(out.loc[0, "Revenue_to_Burn"], 5.0 / 6.0)
    assert out.loc[0, "Revenue_per_Employee"] == 0.1
    assert out.loc[0, "Funding_per_Employee"] == 0.18
    assert out.loc[0, "Burn_per_Employee"] == 0.01
    assert out.loc[0, "Company_Age"] == 6
    assert "Layoff_Ratio" not in out.columns
    assert "Headcount_Change" not in out.columns


def test_add_features_converts_zero_division_to_nan():
    df = pd.DataFrame(
        [
            {
                "Founding_Year": 2022,
                "Total_Funding_USD_Millions": 2.0,
                "Revenue_ARR_Millions": 0.5,
                "Monthly_Burn_Rate_Millions": 0.0,
                "Peak_Headcount_2023": 0,
            }
        ]
    )
    out = add_features(df)
    assert np.isnan(out.loc[0, "Funding_to_Burn"])
    assert np.isnan(out.loc[0, "Revenue_to_Burn"])
    assert np.isnan(out.loc[0, "Revenue_per_Employee"])
    assert np.isnan(out.loc[0, "Funding_per_Employee"])
    assert np.isnan(out.loc[0, "Burn_per_Employee"])


def test_winsorizer_caps_outliers_from_training_fit_only():
    X_train = np.array([[float(i)] for i in range(101)])
    win = Winsorizer(upper=0.99).fit(X_train)
    assert np.isclose(win.caps_[0], 99.0)

    transformed = win.transform(np.array([[10.0], [500.0]]))
    assert transformed[0, 0] == 10.0
    assert np.isclose(transformed[1, 0], 99.0)


def test_portable_model_matches_sklearn_joblib_within_epsilon():
    import joblib
    import sklearn
    from deadpool.config import get_settings
    from deadpool.model_service import SAMPLE_PRESETS
    from deadpool.portable_model import PortableChampionPipeline

    settings = get_settings()
    portable = PortableChampionPipeline.load(settings.portable_npz_path, settings.portable_json_path)
    df = pd.DataFrame([p["payload"] for p in SAMPLE_PRESETS])
    p_port = portable.predict_proba(df)[:, 1]
    assert np.all((p_port >= 0.0) & (p_port <= 1.0))

    if sklearn.__version__.startswith("1.6.") and settings.champion_pipeline_path.exists():
        sk_pipe = joblib.load(settings.champion_pipeline_path)
        p_sk = sk_pipe.predict_proba(df)[:, 1]
        assert np.max(np.abs(p_sk - p_port)) < 1e-12
