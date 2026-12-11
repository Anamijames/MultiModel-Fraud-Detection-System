"""
fraud_features.py
=================
Single source of truth for data loading, feature engineering and scoring.

The training notebook, the Streamlit app (and later the FastAPI service) all import
this module, so training and serving can never drift apart.

Two feature sets come out of one FeatureBuilder
-----------------------------------------------
* WIDE   (~450 features): every transaction / identity column (V1-V339, M1-M9, id_*,
  DeviceInfo ...) plus engineered features (time, e-mail / browser / OS parts, frequency
  counts, client "UID" aggregates). Used by the high-accuracy models.
* COMPACT (32 features): only fields a person can type into a form. Used by the
  Streamlit "live form" demo, because a model trained on 450 columns cannot be fed
  450 columns by hand.

Leakage rules
-------------
* Everything learned from data (category levels, counts, per-client amount sums) is fit on
  the training split only.
* On the training rows themselves, counts / means are computed *leave-one-out* (the row is
  not allowed to count itself), so training rows look like validation / test rows do.
* Missing values stay NaN (LightGBM / XGBoost / CatBoost handle them natively).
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

# Numeric-coded columns that are treated as numbers (plus frequency counts below)
BASE_NUMERIC = ["TransactionAmt", "card1", "card2", "card3", "card5", "addr1", "addr2", "dist1", "dist2"]
C_COLS = [f"C{i}" for i in range(1, 15)]
D_COLS = [f"D{i}" for i in range(1, 16)]
V_COLS = [f"V{i}" for i in range(1, 340)]
ID_NUMERIC = [f"id_{i:02d}" for i in list(range(1, 12)) + [13, 14, 17, 18, 19, 20, 21, 22, 24, 25, 26, 32]]
NUMERIC_RAW = BASE_NUMERIC + C_COLS + D_COLS + V_COLS + ID_NUMERIC

M_COLS = [f"M{i}" for i in range(1, 10)]
ID_CATEGORICAL = [f"id_{i}" for i in (12, 15, 16, 23, 27, 28, 29, 30, 31, 33, 34, 35, 36, 37, 38)]
CATEGORICAL_RAW = (["ProductCD", "card4", "card6", "P_emaildomain", "R_emaildomain"] + M_COLS
                   + ID_CATEGORICAL + ["DeviceType", "DeviceInfo"])
# Categorical columns that are derived from the raw ones
CATEGORICAL_DERIVED = ["P_provider", "R_provider", "P_suffix", "os_family", "browser_family", "device_vendor"]
CATEGORICAL_ALL = CATEGORICAL_RAW + CATEGORICAL_DERIVED

# Columns whose training-set frequency is used as an extra feature
FREQ_COLS = ["card1", "card2", "card3", "card5", "addr1", "addr2",
             "P_emaildomain", "R_emaildomain", "id_30", "id_31", "id_33", "DeviceInfo"]

# Columns that define a "client" (card + billing address); UID2 adds the account start day
UID_COLS = ["card1", "card2", "card3", "card5", "addr1", "addr2"]

MAX_LEVELS = 30          # keep the 30 most common levels per categorical column
OTHER_LEVEL = "other"    # everything else (and unseen values at inference)

# ---- the compact feature set (what a form can supply) ----
COMPACT_NUMERIC = ["TransactionAmt", "card1", "card2", "card3", "card5", "addr1", "addr2", "dist1",
                   "C1", "C2", "C6", "C11", "C13", "C14", "D1", "D4", "D10", "D15"]
COMPACT_CATEGORICAL = ["ProductCD", "card4", "card6", "P_emaildomain", "R_emaildomain", "DeviceType"]
COMPACT_ENGINEERED = ["amt_log", "amt_cents", "hour", "email_match",
                      "card1_freq", "card2_freq", "addr1_freq", "P_emaildomain_freq"]
COMPACT_FEATURES = COMPACT_NUMERIC + COMPACT_ENGINEERED + COMPACT_CATEGORICAL

UID_FEATURES = ["uid1_cnt", "uid1_amt_mean", "uid1_amt_ratio", "uid2_cnt", "uid2_amt_mean", "uid2_amt_ratio"]

_FLOAT_COLS = set(NUMERIC_RAW) - {"TransactionAmt"}


# --------------------------------------------------------------------------- #
# Loading
# --------------------------------------------------------------------------- #
def load_raw(data_dir: str | Path = ".", nrows: int | None = None) -> pd.DataFrame:
    """Read transaction.csv + identity.csv with ALL their columns (compact dtypes)."""
    data_dir = Path(data_dir)
    t_head = pd.read_csv(data_dir / "transaction.csv", nrows=0).columns
    i_head = pd.read_csv(data_dir / "identity.csv", nrows=0).columns
    t_types = {c: "float32" for c in t_head if c in _FLOAT_COLS}
    i_types = {c: "float32" for c in i_head if c in _FLOAT_COLS}
    trans = pd.read_csv(data_dir / "transaction.csv", nrows=nrows, dtype=t_types)
    ident = pd.read_csv(data_dir / "identity.csv", dtype=i_types).drop_duplicates(subset=ID_COL)
    dup = ident.duplicated(subset=ID_COL).sum()
    if dup:
        print(f"[load_raw] dropped {dup} duplicate identity rows")
    ident = ident.drop_duplicates(subset=ID_COL)
    return trans.merge(ident, on=ID_COL, how="left")


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def _clean_text(series: pd.Series) -> pd.Series:
    """lower-case strings, keep missing as NaN (object dtype)."""
    s = series.astype("string").str.strip().str.lower()
    return s.astype(object).where(s.notna(), np.nan)


def _to_object(s: pd.Series) -> pd.Series:
    return s.astype(object).where(s.notna(), np.nan)


def _family(series: pd.Series) -> pd.Series:
    """'chrome 63.0 for android' -> 'chrome for android' (strip version numbers)."""
    s = series.astype("string").str.replace(r"[\d._]+", "", regex=True).str.replace(r"\s+", " ", regex=True).str.strip()
    s = s.where(s != "", pd.NA)
    return _to_object(s)


def _regex_part(series: pd.Series, pattern: str) -> pd.Series:
    s = series.astype("string").str.extract(pattern, expand=False)
    return _to_object(s)


# --------------------------------------------------------------------------- #
# Feature builder
# --------------------------------------------------------------------------- #
class FeatureBuilder:
    """Fit on the training split, then transform any raw frame into model features.

    * ``fit_transform(train_df)`` -> training features (leave-one-out counts / means).
    * ``transform(other_df)``    -> validation / test / production features.

    Input frames may miss columns (an API request or a form omits optional fields): absent
    columns are treated as missing values. An optional input column ``hour`` (0-23)
    overrides the hour derived from ``TransactionDT``.
    """

    def __init__(self, max_levels: int = MAX_LEVELS):
        self.max_levels = max_levels
        self.cat_levels_: dict[str, list[str]] = {}
        self.freq_counts_: dict[str, pd.Series] = {}
        self.uid_stats_: dict[str, tuple[pd.Series, pd.Series]] = {}   # key -> (count, amount sum)
        self.n_train_ = 0
        self.feature_names_: list[str] = []
        self.categorical_features_: list[str] = []
        self.compact_names_: list[str] = []
        self.is_fitted_ = False

    # ---- small helpers ---------------------------------------------------- #
    @staticmethod
    def _col(df: pd.DataFrame, name: str) -> pd.Series:
        if name in df.columns:
            return df[name]
        return pd.Series(np.nan, index=df.index, dtype="float64")

    def _text(self, df: pd.DataFrame, name: str) -> pd.Series:
        return _clean_text(self._col(df, name))

    def _derived_text(self, df: pd.DataFrame) -> dict[str, pd.Series]:
        p = self._text(df, "P_emaildomain")
        r = self._text(df, "R_emaildomain")
        return {
            "P_provider": _regex_part(p, r"^([^.]+)"),
            "R_provider": _regex_part(r, r"^([^.]+)"),
            "P_suffix": _regex_part(p, r"\.(.+)$"),
            "os_family": _family(self._text(df, "id_30")),
            "browser_family": _family(self._text(df, "id_31")),
            "device_vendor": _regex_part(self._text(df, "DeviceInfo"), r"^([a-z]+)"),
        }

    def _uid_keys(self, df: pd.DataFrame) -> dict[str, pd.Series]:
        key = None
        SEP = "\x1f"  # ASCII unit separator, unlikely to appear in any string
        for c in UID_COLS:
            s = pd.to_numeric(self._col(df, c), errors="coerce").astype("string").fillna("na")
            key = s if key is None else key + SEP + s
        card1_ok = pd.to_numeric(self._col(df, "card1"), errors="coerce").notna()
        uid1 = _to_object(key.where(card1_ok))

        dt = pd.to_numeric(self._col(df, TIME_COL), errors="coerce")
        d1 = pd.to_numeric(self._col(df, "D1"), errors="coerce")
        start_day = np.floor(dt / 86400.0 - d1)
        start_s = start_day.astype("string")
        uid2 = _to_object((key + "|" + start_s).where(card1_ok & start_day.notna()))
        return {"uid1": uid1, "uid2": uid2}

    # ---- fit -------------------------------------------------------------- #
    def fit(self, df: pd.DataFrame) -> "FeatureBuilder":
        self.n_train_ = int(len(df))
        derived = self._derived_text(df)
        for c in CATEGORICAL_ALL:
            s = (derived[c] if c in derived else self._text(df, c)).dropna()
            levels = [str(v) for v in s.value_counts().index[: self.max_levels]]
            self.cat_levels_[c] = [v for v in levels if v != OTHER_LEVEL]

        for c in FREQ_COLS:
            raw = self._text(df, c) if c in CATEGORICAL_RAW else self._col(df, c).astype("float64")
            self.freq_counts_[c] = raw.value_counts()

        amt = pd.to_numeric(self._col(df, "TransactionAmt"), errors="coerce")
        for name, key in self._uid_keys(df).items():
            g = pd.DataFrame({"k": key, "a": amt}).dropna(subset=["k"]).groupby("k")["a"]
            self.uid_stats_[name] = (g.size(), g.sum())

        self.is_fitted_ = True
        self.feature_names_ = list(self._build(df.head(0), loo=False).columns)
        self.categorical_features_ = [c for c in CATEGORICAL_ALL if c in self.feature_names_]
        self.compact_names_ = [c for c in COMPACT_FEATURES if c in self.feature_names_]
        return self

    # ---- transform -------------------------------------------------------- #
    def _build(self, df: pd.DataFrame, loo: bool) -> pd.DataFrame:
        feats: dict[str, pd.Series] = {}
        idx = df.index

        # raw numeric columns
        for c in NUMERIC_RAW:
            feats[c] = pd.to_numeric(self._col(df, c), errors="coerce").astype("float32")
        amt = pd.to_numeric(self._col(df, "TransactionAmt"), errors="coerce").astype("float64")

        # amount features
        feats["amt_log"] = np.log1p(amt.clip(lower=0)).astype("float32")
        feats["amt_cents"] = np.round(amt % 1, 3).astype("float32")

        # time features
        if TIME_COL in df.columns:
            dt = pd.to_numeric(df[TIME_COL], errors="coerce")
            hour_from_dt = (dt // 3600) % 24
            dow = (dt // 86400) % 7
        else:
            hour_from_dt = pd.Series(np.nan, index=idx)
            dow = pd.Series(np.nan, index=idx)
        hour = pd.to_numeric(df["hour"], errors="coerce") if "hour" in df.columns else hour_from_dt
        feats["hour"] = hour.astype("float32")
        feats["dow"] = dow.astype("float32")

        # has identity record
        feats["has_identity"] = (self._col(df, "id_01").notna().astype("float32") if "id_01" in df.columns
                                 else pd.Series(np.nan, index=idx, dtype="float32"))

        # e-mail match (NaN if either side unknown)
        p, r = self._text(df, "P_emaildomain"), self._text(df, "R_emaildomain")
        both = p.notna() & r.notna()
        feats["email_match"] = pd.Series(np.where(both, (p == r).astype("float32"), np.nan), index=idx).astype("float32")

        # frequency features (train-set counts; leave-one-out on training rows)
        sub = 1.0 if loo else 0.0
        n = max(self.n_train_ - sub, 1.0)
        for c in FREQ_COLS:
            raw = self._text(df, c) if c in CATEGORICAL_RAW else self._col(df, c).astype("float64")
            cnt = raw.map(self.freq_counts_[c]).astype("float64").to_numpy()
            cnt = np.clip(np.nan_to_num(cnt, nan=0.0) - sub, 0.0, None)   # unseen -> 0
            cnt = np.where(raw.notna().to_numpy(), cnt, np.nan)           # missing -> NaN
            feats[f"{c}_freq"] = pd.Series(cnt, index=idx).astype("float32")

        # ---- client (UID) aggregates: leave-one-out on training rows ----
        for name, key in self._uid_keys(df).items():
            cnt_s, sum_s = self.uid_stats_[name]
            k = key.where(key.notna())
            # Calculate the count and sum for each unique key
            cnt   = np.nan_to_num(k.map(cnt_s).astype("float64").to_numpy(), nan=0.0)
            total = np.nan_to_num(k.map(sum_s).astype("float64").to_numpy(), nan=0.0)
            if loo:
                cnt   = np.clip(cnt   - 1.0,                        0.0, None)
                total = np.clip(total - amt.fillna(0.0).to_numpy(), 0.0, None)
            with np.errstate(divide="ignore", invalid="ignore"):
                mean  = np.where(cnt > 0, total / cnt, np.nan)
                ratio = np.where(mean > 0, amt.to_numpy() / mean, np.nan)
            has = k.notna().to_numpy()
            feats[f"{name}_cnt"]       = pd.Series(np.where(has, cnt,   np.nan), index=idx).astype("float32")
            feats[f"{name}_amt_mean"]  = pd.Series(np.where(has, mean,  np.nan), index=idx).astype("float32")
            feats[f"{name}_amt_ratio"] = pd.Series(np.where(has, ratio, np.nan), index=idx).astype("float32")

        # categorical features with fixed category lists
        derived = self._derived_text(df)
        for c in CATEGORICAL_ALL:
            levels = self.cat_levels_[c]
            s = derived[c] if c in derived else self._text(df, c)
            s = s.where(s.isna() | s.isin(levels), OTHER_LEVEL)
            feats[c] = pd.Series(pd.Categorical(s, categories=levels + [OTHER_LEVEL]), index=idx)

        return pd.DataFrame(feats, index=idx)

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        if not self.is_fitted_:
            raise RuntimeError("FeatureBuilder must be fitted before transform().")
        return self._build(df, loo=False)[self.feature_names_]

    def fit_transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Fit on `df` and return its features (leave-one-out for counts / means)."""
        self.fit(df)
        return self._build(df, loo=True)[self.feature_names_]


# --------------------------------------------------------------------------- #
# Scorers (what is stored in the bundle)
# --------------------------------------------------------------------------- #
def make_catboost_frame(X: pd.DataFrame, cat_features: list[str]) -> pd.DataFrame:
    """CatBoost needs categorical columns as strings (no NaN, no pandas Categorical)."""
    X = X.copy()
    for c in cat_features:
        col = X[c].astype(object)
        X[c] = col.where(col.notna(), "missing").astype(str)
    return X


class GBDTScorer:
    """A fitted LightGBM / XGBoost / CatBoost model plus the feature columns it expects."""

    def __init__(self, model, features: list[str], kind: str, cat_features: list[str] | None = None):
        assert kind in ("lgbm", "xgb", "cat")
        self.model, self.features, self.kind = model, list(features), kind
        self.cat_features = [c for c in (cat_features or []) if c in self.features]

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        Xs = X[self.features]
        if self.kind == "cat":
            Xs = make_catboost_frame(Xs, self.cat_features)
        return np.asarray(self.model.predict_proba(Xs))[:, 1]


class RankNormalizer:
    """Maps a raw model score to 0-1 using the score distribution seen on validation data."""

    def __init__(self, n_points: int = 1001):
        self.n_points = n_points
        self.q_: np.ndarray | None = None
        self.grid_: np.ndarray | None = None

    def fit(self, scores: np.ndarray) -> "RankNormalizer":
        q = np.quantile(np.asarray(scores, dtype="float64"), np.linspace(0, 1, self.n_points))
        self.q_ = np.maximum.accumulate(q) + np.arange(self.n_points) * 1e-12   # strictly increasing
        self.grid_ = np.linspace(0, 1, self.n_points)
        return self

    def transform(self, scores: np.ndarray) -> np.ndarray:
        return np.interp(np.asarray(scores, dtype="float64"), self.q_, self.grid_)


class EnsembleScorer:
    """Weighted average of rank-normalised member scores (deployable: no batch needed)."""

    def __init__(self, members: dict[str, GBDTScorer], normalizers: dict[str, RankNormalizer], weights: dict[str, float]):
        self.members, self.normalizers, self.weights = members, normalizers, weights
        self.features = sorted({f for m in members.values() for f in m.features})

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        total = np.zeros(len(X), dtype="float64")
        for name, member in self.members.items():
            total += self.weights[name] * self.normalizers[name].transform(member.predict(X))
        return total


# --------------------------------------------------------------------------- #
# Scoring helpers (notebook, Streamlit app, future FastAPI service)
# --------------------------------------------------------------------------- #
def score_dataframe(bundle: dict, raw_df: pd.DataFrame, model_name: str) -> np.ndarray:
    """Fraud score for every row of a raw dataframe (columns as in the Kaggle CSVs)."""
    X = bundle["builder"].transform(raw_df)
    return bundle["scorers"][model_name].predict(X)


def risk_level(score: float, threshold: float) -> str:
    """LOW / MEDIUM / HIGH relative to the model's decision threshold."""
    if score >= threshold:
        return "HIGH"
    if score >= 0.5 * threshold:
        return "MEDIUM"
    return "LOW"


# --------------------------------------------------------------------------- #
# Batch scoring (CSV upload in the app, bulk endpoint in the future API)
# --------------------------------------------------------------------------- #
KNOWN_INPUT_COLUMNS = set(NUMERIC_RAW) | set(CATEGORICAL_RAW) | {TIME_COL, "hour"}


def batch_score(bundle: dict, raw_df: pd.DataFrame, model_name: str, threshold: float,
                max_rows: int = 100_000) -> pd.DataFrame:
    """Score many raw rows. Returns id (if present), fraud_score, flagged and the label (if present)."""
    if len(raw_df) == 0:
        raise ValueError("The file has no rows.")
    if len(raw_df) > max_rows:
        raise ValueError(f"Too many rows ({len(raw_df):,}); the limit is {max_rows:,}.")
    known = KNOWN_INPUT_COLUMNS & set(raw_df.columns)
    if len(known) < 3:
        raise ValueError("None of the expected columns were found. Use the original Kaggle column names "
                         "(TransactionAmt, ProductCD, card1, ..., V1-V339, id_01, ...).")
    scores = score_dataframe(bundle, raw_df, model_name)
    out = pd.DataFrame(index=raw_df.index)
    if ID_COL in raw_df.columns:
        out[ID_COL] = raw_df[ID_COL]
    out["fraud_score"] = scores
    out["flagged"] = scores >= threshold
    if TARGET in raw_df.columns:
        out[TARGET] = raw_df[TARGET]
    return out.reset_index(drop=True)
