"""
Fraud Detection System - Streamlit app
======================================
Loads the single bundle written by Fraud-Detection.ipynb (artifacts/fraud_bundle.joblib)
and scores transactions with exactly the same feature code used in training
(fraud_features.py), so there is no train / serve mismatch.

Run:  streamlit run app.py
"""

from __future__ import annotations

import os
import sys
import warnings
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

APP_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(APP_DIR))
import fraud_features as ff  # noqa: E402  (must be importable to unpickle the bundle)

warnings.filterwarnings("ignore", message=".*eval_set.*")

BUNDLE_PATH = Path(os.environ.get("FRAUD_BUNDLE_PATH", APP_DIR / "artifacts" / "fraud_bundle.joblib"))

st.set_page_config(page_title="Fraud Detection System", page_icon="🔍", layout="wide")


# --------------------------------------------------------------------------- #
# Model loading
# --------------------------------------------------------------------------- #
@st.cache_resource(show_spinner="Loading model...")
def load_bundle(path: str):
    """Return (bundle, error_message). Never raises, so the intro page always renders."""
    try:
        return joblib.load(path), None
    except FileNotFoundError:
        return None, f"Model file not found: {path}"
    except Exception as exc:  # corrupt file, version mismatch, ...
        return None, f"Could not load the model file ({type(exc).__name__}: {exc})"


bundle, load_error = load_bundle(str(BUNDLE_PATH))

st.title("🔍 Fraud Detection System")
st.markdown("**Dataset:** IEEE-CIS Fraud Detection - Vesta real-world e-commerce transactions (Kaggle)")
st.markdown("---")

page = st.sidebar.radio("Navigation", ["🏠 Introduction", "📊 Model Performance", "🎯 Live Prediction"])


def require_bundle() -> None:
    if bundle is None:
        st.error(f"❌ {load_error}")
        st.info("Run **Fraud-Detection.ipynb** first. It creates `artifacts/fraud_bundle.joblib` next to this file.")
        st.stop()


# --------------------------------------------------------------------------- #
# Page: Introduction
# --------------------------------------------------------------------------- #
if page == "🏠 Introduction":
    left, right = st.columns(2)
    with left:
        st.subheader("📌 Problem statement")
        st.write(
            "Online card fraud costs merchants and banks billions every year. This project predicts whether an "
            "e-commerce transaction is fraudulent from information that is available at payment time."
        )
        st.subheader("🎯 Approach")
        st.markdown(
            """
            - **Time-based split** (train on the past, test on the future) - no leakage
            - **Gradient-boosted trees** (LightGBM, XGBoost) tuned with **Optuna** on PR-AUC
            - Class imbalance handled with **class weights + a tuned decision threshold** (no SMOTE)
            - Missing values stay missing; categoricals use fixed, saved category lists
            - One shared feature module for training, this app and the future API
            """
        )
    with right:
        st.subheader("📂 Dataset overview")
        st.markdown(
            """
            | Detail | Info |
            |--------|------|
            | Source | Kaggle - IEEE-CIS Fraud Detection |
            | Rows | 590,540 transactions |
            | Raw columns | 434 (393 transaction + 41 identity) |
            | Target | `isFraud` (binary) |
            | Fraud rate | about 3.5 % (highly imbalanced) |
            """
        )
        st.subheader("🤖 Models compared")
        st.markdown("1. Logistic Regression  \n2. Random Forest  \n3. LightGBM *(Optuna-tuned)*  \n4. XGBoost *(Optuna-tuned)*")

    st.subheader("🔄 Pipeline")
    st.markdown(
        "1. Load data → 2. Time-ordered train / validation / test split → 3. Feature engineering (fit on train only) → "
        "4. Baselines → 5. Optuna tuning with early stopping → 6. Threshold selection on validation → "
        "7. Final evaluation on the untouched test set → 8. Save one bundle → 9. Serve (Streamlit now, FastAPI next)"
    )
    if bundle is not None:
        meta = bundle["meta"]
        st.caption(
            f"Loaded model bundle: {len(meta['feature_names'])} features · trained on {meta['n_train']:,} transactions · "
            f"train fraud rate {100 * meta['fraud_rate_train']:.2f} %"
        )
    else:
        st.warning(f"{load_error} - run the notebook to create it. The other pages need it.")

# --------------------------------------------------------------------------- #
# Page: Model performance
# --------------------------------------------------------------------------- #
elif page == "📊 Model Performance":
    require_bundle()
    st.subheader("📊 Test-set performance")
    meta = bundle["meta"]
    st.caption(
        f"Evaluated on the most recent {meta['n_test']:,} transactions (never used for training, tuning or threshold "
        "selection). Thresholds were chosen on the validation split."
    )

    metrics = pd.DataFrame(bundle["metrics"])
    points = list(metrics["Operating point"].unique())
    point = st.radio("Operating point", points, horizontal=True,
                     help="max-F1 balances precision and recall; the recall target catches more fraud but flags more legitimate transactions.")
    view = metrics[metrics["Operating point"] == point].sort_values("PR-AUC", ascending=False)
    shown = view[["Model", "Threshold", "ROC-AUC", "PR-AUC", "F1", "Precision", "Recall", "TP", "FP", "FN", "TN"]]
    st.dataframe(
        shown,
        column_config={
            c: st.column_config.NumberColumn(format="%.4f")
            for c in ["Threshold", "ROC-AUC", "PR-AUC", "F1", "Precision", "Recall"]
        },
        hide_index=True,
        width="stretch",
        alt="Test-set fraud detection model performance metrics",
    )

    fig, ax = plt.subplots(figsize=(9, 4))
    view.set_index("Model")[["F1", "Precision", "Recall", "ROC-AUC"]].plot.bar(ax=ax, rot=15)
    ax.set_ylim(0, 1)
    ax.set_title(f"Test metrics ({point})")
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

    st.markdown(
        "**How to read this:** ROC-AUC and PR-AUC measure how well the model *ranks* fraud above legitimate transactions "
        "(independent of the threshold). F1, precision and recall depend on the threshold: lowering it raises recall and "
        "lowers precision."
    )

# --------------------------------------------------------------------------- #
# Page: Live prediction
# --------------------------------------------------------------------------- #
else:
    require_bundle()
    builder = bundle["builder"]
    st.subheader("🎯 Live transaction scoring")

    top_l, top_r = st.columns(2)
    model_name = top_l.selectbox("🤖 Model", list(bundle["models"].keys()))
    thr_choices = {
        "Balanced (max F1)": "f1",
        f"High recall (≥ {bundle['target_recall']:.0%} of fraud caught)": "recall",
    }
    thr_label = top_r.radio("Decision threshold", list(thr_choices), horizontal=True)
    threshold = float(bundle["thresholds"][model_name][thr_choices[thr_label]])
    st.caption(
        f"Threshold for {model_name}: **{threshold:.4f}**. Fields left empty are treated as *unknown*, "
        "exactly as missing values are in the training data."
    )
    st.markdown("---")

    def level_select(label: str, col: str, default: str | None, key: str, upper: bool = False):
        options = [None] + list(builder.cat_levels_[col]) + [ff.OTHER_LEVEL]
        idx = options.index(default) if default in options else 0

        def fmt(v):
            if v is None:
                return "Unknown / not provided"
            return v.upper() if upper else v

        return st.selectbox(label, options, index=idx, format_func=fmt, key=key)

    def optional_number(label: str, default: float | None, key: str, help_text: str | None = None):
        return st.number_input(label, min_value=0.0, value=default, step=1.0, placeholder="Unknown",
                               help=help_text, key=key)

    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown("##### 💳 Transaction")
        amount = st.number_input("Transaction amount (USD)", min_value=0.0, value=120.0, step=10.0, key="amt")
        hour = st.slider("Hour of day (0-23)", 0, 23, 14, key="hour")
        product = level_select("Product code (ProductCD)", "ProductCD", "w", "product", upper=True)
        device = level_select("Device type", "DeviceType", None, "device")
        dist1 = optional_number("Distance (dist1)", None, "dist1", "Anonymised distance field.")
    with c2:
        st.markdown("##### 🏦 Card")
        card1 = st.number_input("card1 (card identifier)", min_value=0, value=9500, step=1, key="card1")
        card2 = optional_number("card2", 321.0, "card2")
        card3 = optional_number("card3", 150.0, "card3")
        card4 = level_select("Card network (card4)", "card4", "visa", "card4")
        card5 = optional_number("card5", 226.0, "card5")
        card6 = level_select("Card type (card6)", "card6", "debit", "card6")
    with c3:
        st.markdown("##### 📍 Address & e-mail")
        addr1 = optional_number("Billing region (addr1)", 299.0, "addr1")
        addr2 = optional_number("Billing country code (addr2)", 87.0, "addr2")
        p_email = level_select("Purchaser e-mail domain", "P_emaildomain", "gmail.com", "pemail")
        r_email = level_select("Recipient e-mail domain", "R_emaildomain", None, "remail")

    with st.expander("Counters (C) and timing (D) features - Vesta anonymises these", expanded=False):
        ec1, ec2 = st.columns(2)
        with ec1:
            st.caption("C features are counts (for example how many addresses or cards are linked to the payment).")
            cvals = {f"C{i}": st.number_input(f"C{i}", min_value=0, value=1, step=1, key=f"C{i}")
                     for i in (1, 2, 6, 11, 13, 14)}
        with ec2:
            st.caption("D features are time deltas in days (for example since a previous transaction). Leave empty if unknown.")
            dvals = {f"D{i}": optional_number(f"D{i}", 10.0 if i == 1 else None, f"D{i}") for i in (1, 4, 10, 15)}

    st.markdown("---")
    if st.button("🔍 Score this transaction", type="primary", width="stretch"):
        row = {
            "TransactionAmt": amount, "hour": hour, "ProductCD": product, "DeviceType": device, "dist1": dist1,
            "card1": card1, "card2": card2, "card3": card3, "card4": card4, "card5": card5, "card6": card6,
            "addr1": addr1, "addr2": addr2, "P_emaildomain": p_email, "R_emaildomain": r_email,
            **cvals, **dvals,
        }
        row = {k: (np.nan if v is None else v) for k, v in row.items()}
        raw_df = pd.DataFrame([row])

        try:
            score = float(ff.score_dataframe(bundle, raw_df, model_name)[0])
        except Exception as exc:
            st.error(f"Scoring failed: {type(exc).__name__}: {exc}")
            st.stop()

        flagged = score >= threshold
        risk = ff.risk_level(score, threshold)
        risk_color = {"LOW": "green", "MEDIUM": "orange", "HIGH": "red"}[risk]
        risk_icon = {"LOW": "🟢", "MEDIUM": "🟡", "HIGH": "🔴"}[risk]

        st.subheader("🧾 Result")
        res_col, gauge_col = st.columns([1, 2])
        with res_col:
            if flagged:
                st.error("### 🚨 Flagged as likely FRAUD")
                st.markdown("The score is at or above the decision threshold - review this transaction.")
            else:
                st.success("### ✅ Looks LEGITIMATE")
                st.markdown("The score is below the decision threshold.")
            st.metric("Fraud score", f"{score:.4f}")
            st.metric("Decision threshold", f"{threshold:.4f}")
            st.markdown(
                f"**Risk level:** <span style='color:{risk_color}; font-size:18px'>{risk_icon} {risk}</span>",
                unsafe_allow_html=True,
            )
            st.caption("The score ranks risk; it is not a calibrated probability. Risk level compares it with the threshold.")

        with gauge_col:
            xmax = float(min(1.0, max(threshold * 2.0, score * 1.15, 0.05)))
            fig, ax = plt.subplots(figsize=(6, 2.2))
            ax.barh(["Fraud score"], [score], color="#e74c3c" if flagged else "#2ecc71")
            ax.axvline(threshold, color="black", linestyle="--", linewidth=1.3, label=f"Threshold ({threshold:.3f})")
            ax.axvline(0.5 * threshold, color="gray", linestyle=":", linewidth=1.1, label="Medium-risk zone starts")
            ax.set_xlim(0, xmax)
            ax.set_xlabel("Model score")
            ax.set_title(f"Fraud score: {score:.4f}", fontsize=13, fontweight="bold")
            ax.legend(loc="lower right", fontsize=8)
            plt.tight_layout()
            st.pyplot(fig)
            plt.close(fig)

            st.markdown("**📋 Input summary**")
            summary = pd.DataFrame({
                "Field": list(row.keys()),
                "Value": ["-" if pd.isna(v) else str(v) for v in row.values()],
            })
            st.dataframe(summary, hide_index=True, width="stretch")

st.markdown("---")
st.markdown(
    "<div style='text-align:center; color:gray; font-size:12px'>"
    "Fraud Detection System · LightGBM / XGBoost · IEEE-CIS Vesta dataset · demo only, not for production risk decisions"
    "</div>",
    unsafe_allow_html=True,
)
