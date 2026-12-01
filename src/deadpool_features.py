import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin

def add_features(df):
    # New ratio features from raw columns (uses the EARLIER 2023 headcount)
    d = df.copy()
    peak, burn = d["Peak_Headcount_2023"], d["Monthly_Burn_Rate_Millions"]
    fund, arr = d["Total_Funding_USD_Millions"], d["Revenue_ARR_Millions"]
    d["Funding_Efficiency"] = arr / (fund + 1)
    d["Funding_to_Burn"] = fund / burn
    d["Burn_Funding_Ratio"] = burn / (fund + 1)
    d["Revenue_to_Burn"] = arr / (burn * 12)
    d["Revenue_per_Employee"] = arr / peak
    d["Funding_per_Employee"] = fund / peak
    d["Burn_per_Employee"] = burn / peak
    d["Company_Age"] = 2026 - d["Founding_Year"]
    # Timing-risk features: used ONLY in the timing-risk test, never in the main model
    if "Layoffs_2024_2025" in d.columns:
        d["Layoff_Ratio"] = d["Layoffs_2024_2025"] / peak
    if "Current_Headcount_2026" in d.columns:
        d["Headcount_Change"] = (d["Current_Headcount_2026"] - peak) / peak   # needs 2026 data
    return d.replace([np.inf, -np.inf], np.nan)

class Winsorizer(BaseEstimator, TransformerMixin):
    # Caps extreme values at the 99th percentile (cap learned from training data only)
    def __init__(self, upper=0.99):
        self.upper = upper
    def fit(self, X, y=None):
        self.caps_ = np.nanquantile(np.asarray(X, dtype=float), self.upper, axis=0)
        return self
    def transform(self, X):
        return np.minimum(np.asarray(X, dtype=float), self.caps_)
