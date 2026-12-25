import numpy as np
import pandas as pd

ADDON_COLS = [
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
]

FEATURE_COLS = [
    "gender",
    "SeniorCitizen",
    "Partner",
    "Dependents",
    "tenure",
    "PhoneService",
    "MultipleLines",
    "InternetService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
    "Contract",
    "PaperlessBilling",
    "PaymentMethod",
    "MonthlyCharges",
    "TotalCharges",
    "charge_to_avg_ratio",
    "is_month_to_month",
    "num_addons",
]


def clean_and_engineer(df: pd.DataFrame) -> pd.DataFrame:
    d = df.copy()
    d["TotalCharges"] = pd.to_numeric(d["TotalCharges"], errors="coerce").fillna(0.0)
    d["tenure"] = pd.to_numeric(d["tenure"], errors="coerce").fillna(0.0)
    d["MonthlyCharges"] = pd.to_numeric(d["MonthlyCharges"], errors="coerce").fillna(0.0)

    implied_avg = np.where(d["tenure"] > 0, d["TotalCharges"] / d["tenure"], d["MonthlyCharges"])
    d["charge_to_avg_ratio"] = np.where(implied_avg > 0, d["MonthlyCharges"] / implied_avg, 1.0)
    d["is_month_to_month"] = (d["Contract"] == "Month-to-month").astype(int)
    d["num_addons"] = (d[ADDON_COLS] == "Yes").sum(axis=1)

    if "Churn" in d.columns and "target" not in d.columns:
        d["target"] = (d["Churn"] == "Yes").astype(int)

    return d
