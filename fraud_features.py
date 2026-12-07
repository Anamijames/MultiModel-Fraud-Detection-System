"""
fraud_features.py
=================
Single source of truth for data loading, feature engineering and scoring.

The training notebook, the Streamlit app (and later the FastAPI service) all import
this module, so training and serving can never drift apart.

Design notes
------------
* Only columns that a real client can supply at prediction time are used
  (no 400+ anonymised V-columns that would be missing in production).
* Missing values stay as NaN. XGBoost / LightGBM handle them natively, so there is
  no -999 sentinel and no StandardScaler (trees do not need scaling).
* Categorical columns use a *fixed* category list learned on the training split, so
  encoding is identical at training and inference time.
* Everything learned from data (category levels, frequency maps) is fit on the
  training split only -> no leakage into validation / test.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

# --------------------------------------------------------------------------- #
# Column configuration
# --------------------------------------------------------------------------- #
TARGET = "isFraud"
ID_COL = "TransactionID"
TIME_COL = "TransactionDT"

NUMERIC_RAW = [
    "TransactionAmt",
    "card1", "card2", "card3", "card5",
    "addr1", "addr2", "dist1",
    "C1", "C2", "C6", "C11", "C13", "C14",
    "D1", "D4", "D10", "D15",
]
CATEGORICAL_RAW = [
    "ProductCD", "card4", "card6",
    "P_emaildomain", "R_emaildomain",
    "DeviceType",
]
# Columns whose training-set frequency is used as an extra feature.
FREQ_COLS = ["card1", "card2", "addr1", "P_emaildomain"]

MAX_LEVELS = 30          # keep the 30 most common levels per categorical column
OTHER_LEVEL = "other"    # everything else (and unseen values at inference)

TRANSACTION_COLS = [ID_COL, TARGET, TIME_COL] + NUMERIC_RAW + [
    c for c in CATEGORICAL_RAW if c != "DeviceType"
]
IDENTITY_COLS = [ID_COL, "DeviceType"]


# --------------------------------------------------------------------------- #
# Loading
# --------------------------------------------------------------------------- #
def load_raw(data_dir: str | Path = ".", nrows: int | None = None) -> pd.DataFrame:
    """Read transaction.csv + identity.csv, loading only the columns we use."""
    data_dir = Path(data_dir)
    trans = pd.read_csv(data_dir / "transaction.csv", usecols=TRANSACTION_COLS, nrows=nrows)
    ident = pd.read_csv(data_dir / "identity.csv", usecols=IDENTITY_COLS)
    ident = ident.drop_duplicates(subset=ID_COL)
    df = trans.merge(ident, on=ID_COL, how="left")
    return df


# --------------------------------------------------------------------------- #
# Feature builder
# --------------------------------------------------------------------------- #
def _clean_text(series: pd.Series) -> pd.Series:
    """lower-case strings, keep missing as NaN (object dtype)."""
    s = series.astype("string").str.strip().str.lower()
    return s.astype(object).where(s.notna(), np.nan)


class FeatureBuilder:
    """Fit on the training split, then transform any raw frame into model features.

    Input frames may be missing columns (e.g. an API request that omits optional
    fields): absent columns are treated as missing values.

    Optional extra input column ``hour`` (0-23) overrides the hour derived from
    ``TransactionDT`` - handy for the app / API where only the hour is known.
    """

    def __init__(self, max_levels: int = MAX_LEVELS):
        self.max_levels = max_levels
        self.cat_levels_: dict[str, list[str]] = {}
        self.freq_maps_: dict[str, dict] = {}
        self.feature_names_: list[str] = []
        self.categorical_features_: list[str] = []
        self.is_fitted_ = False

    # ---- helpers --------------------------------------------------------- #
    @staticmethod
    def _col(df: pd.DataFrame, name: str) -> pd.Series:
        if name in df.columns:
            return df[name]
        return pd.Series(np.nan, index=df.index, dtype="float64")

    # ---- fit ------------------------------------------------------------- #
    def fit(self, df: pd.DataFrame) -> "FeatureBuilder":
        for c in CATEGORICAL_RAW:
            s = _clean_text(self._col(df, c)).dropna()
            levels = [str(v) for v in s.value_counts().index[: self.max_levels]]
            levels = [v for v in levels if v != OTHER_LEVEL]
            self.cat_levels_[c] = levels
        for c in FREQ_COLS:
            raw = self._col(df, c)
            if c in CATEGORICAL_RAW:
                raw = _clean_text(raw)
            self.freq_maps_[c] = raw.value_counts(normalize=True).to_dict()
        self.is_fitted_ = True
        self.feature_names_ = list(self._build(df.iloc[:5]).columns)
        self.categorical_features_ = list(CATEGORICAL_RAW)
        return self

    # ---- transform ------------------------------------------------------- #
    def _build(self, df: pd.DataFrame) -> pd.DataFrame:
        out = pd.DataFrame(index=df.index)

        # numeric raw features
        for c in NUMERIC_RAW:
            out[c] = pd.to_numeric(self._col(df, c), errors="coerce").astype("float32")

        # engineered numeric features
        amt = out["TransactionAmt"]
        out["amt_log"] = np.log1p(amt.clip(lower=0)).astype("float32")
        out["amt_cents"] = (np.round(amt % 1, 3)).astype("float32")

        if "hour" in df.columns:
            hour = pd.to_numeric(df["hour"], errors="coerce")
        elif TIME_COL in df.columns:
            hour = (pd.to_numeric(df[TIME_COL], errors="coerce") // 3600) % 24
        else:
            hour = pd.Series(np.nan, index=df.index)
        out["hour"] = hour.astype("float32")

        # e-mail match flag (NaN if either side is unknown)
        p = _clean_text(self._col(df, "P_emaildomain"))
        r = _clean_text(self._col(df, "R_emaildomain"))
        both = p.notna() & r.notna()
        out["email_match"] = pd.Series(
            np.where(both, (p == r).astype("float32"), np.nan), index=df.index
        ).astype("float32")

        # frequency features learned on the training split
        for c in FREQ_COLS:
            raw = self._col(df, c)
            if c in CATEGORICAL_RAW:
                raw = _clean_text(raw)
            mapped = raw.map(self.freq_maps_.get(c, {}))
            freq = np.where(raw.isna(), np.nan, mapped.fillna(0.0).astype("float64"))
            out[f"{c}_freq"] = pd.Series(freq, index=df.index).astype("float32")

        # categorical features with a fixed category list
        for c in CATEGORICAL_RAW:
            levels = self.cat_levels_[c]
            s = _clean_text(self._col(df, c))
            s = s.where(s.isna() | s.isin(levels), OTHER_LEVEL)
            out[c] = pd.Categorical(s, categories=levels + [OTHER_LEVEL])
        return out

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        if not self.is_fitted_:
            raise RuntimeError("FeatureBuilder must be fitted before transform().")
        out = self._build(df)
        return out[self.feature_names_]

    def fit_transform(self, df: pd.DataFrame) -> pd.DataFrame:
        return self.fit(df).transform(df)


# --------------------------------------------------------------------------- #
# Scoring helpers (shared by notebook, Streamlit app and the future FastAPI service)
# --------------------------------------------------------------------------- #
def score_dataframe(bundle: dict, raw_df: pd.DataFrame, model_name: str) -> np.ndarray:
    """Return the fraud score (0-1) for every row of a raw dataframe."""
    X = bundle["builder"].transform(raw_df)
    return bundle["models"][model_name].predict_proba(X)[:, 1]


def risk_level(score: float, threshold: float) -> str:
    """LOW / MEDIUM / HIGH relative to the model's decision threshold."""
    if score >= threshold:
        return "HIGH"
    if score >= 0.5 * threshold:
        return "MEDIUM"
    return "LOW"
