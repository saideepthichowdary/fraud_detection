"""Data cleaning and behavioural feature engineering for the fraud detector."""
from __future__ import annotations
import pandas as pd
import numpy as np

REQUIRED = ["user_id", "amount", "timestamp", "location", "transaction_type", "is_fraud"]


def prepare_transactions(raw: pd.DataFrame) -> pd.DataFrame:
    """Normalize common column names and prepare the project's expected schema."""
    df = raw.copy()
    aliases = {
        "user": "user_id", "customer_id": "user_id", "account_id": "user_id",
        "transaction_amount": "amount", "amt": "amount", "date": "timestamp",
        "transaction_time": "timestamp", "city": "location", "merchant_city": "location",
        "type": "transaction_type", "fraud": "is_fraud", "label": "is_fraud"
    }
    df.columns = [str(c).strip().lower().replace(" ", "_") for c in df.columns]
    df = df.rename(columns={c: aliases[c] for c in df.columns if c in aliases})
    missing = [c for c in REQUIRED if c not in df.columns]
    if missing:
        raise ValueError("Missing columns: " + ", ".join(missing) +
                         ". Required columns: " + ", ".join(REQUIRED))
    df = df[REQUIRED].copy()
    df = df.drop_duplicates()
    df["user_id"] = df["user_id"].fillna("unknown").astype(str)
    df["amount"] = pd.to_numeric(df["amount"], errors="coerce")
    df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce", utc=True)
    df["location"] = df["location"].fillna("Unknown").astype(str)
    df["transaction_type"] = df["transaction_type"].fillna("Unknown").astype(str)
    df["is_fraud"] = pd.to_numeric(df["is_fraud"], errors="coerce").fillna(0).astype(int).clip(0, 1)
    df = df.dropna(subset=["amount", "timestamp"])
    if df.empty:
        raise ValueError("No usable rows remain after cleaning. Check amount and timestamp values.")
    return df.reset_index(drop=True)


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create time, amount-deviation, frequency and unfamiliar-location features."""
    out = df.copy()
    out["hour"] = out["timestamp"].dt.hour
    out["night_time"] = out["hour"].between(0, 4).astype(int)
    user_mean = out.groupby("user_id")["amount"].transform("mean")
    user_max = out.groupby("user_id")["amount"].transform("max")
    out["user_avg_amount"] = user_mean
    out["amount_deviation_ratio"] = out["amount"] / user_mean.replace(0, np.nan)
    out["amount_deviation_ratio"] = out["amount_deviation_ratio"].replace([np.inf, -np.inf], np.nan).fillna(1)
    out["amount_vs_max_ratio"] = out["amount"] / user_max.replace(0, np.nan)
    out["amount_vs_max_ratio"] = out["amount_vs_max_ratio"].replace([np.inf, -np.inf], np.nan).fillna(0)
    out["transaction_frequency"] = out.groupby("user_id")["user_id"].transform("count")
    common_locations = out.groupby("user_id")["location"].transform(lambda s: s.value_counts().index[0])
    out["unfamiliar_location"] = (out["location"] != common_locations).astype(int)
    out["day_of_week"] = out["timestamp"].dt.dayofweek
    return out


FEATURES = ["amount", "hour", "night_time", "amount_deviation_ratio",
            "amount_vs_max_ratio", "transaction_frequency", "unfamiliar_location",
            "day_of_week", "location", "transaction_type"]


def model_matrix(featured: pd.DataFrame):
    X = featured[FEATURES].copy()
    X = pd.get_dummies(X, columns=["location", "transaction_type"], dtype=int)
    return X.replace([np.inf, -np.inf], np.nan).fillna(0)
