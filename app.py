"""
Fraud Detection System - Streamlit app (v3.1)
=============================================
Interactive, recruiter-ready UI over artifacts/fraud_bundle.joblib.
Imports the SAME fraud_features module used in training, so there is no train/serve drift.
Degrades gracefully when optional bundle keys (eda, curves, importance) are absent.

Run:  streamlit run app.py
"""

from __future__ import annotations

import os
import sys
import warnings
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

APP_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(APP_DIR))
import fraud_features as ff  # noqa: E402  (needed to unpickle the bundle)

warnings.filterwarnings("ignore", message=".*eval_set.*")

BUNDLE_PATH = Path(os.environ.get("FRAUD_BUNDLE_PATH", APP_DIR / "artifacts" / "fraud_bundle.joblib"))

st.set_page_config(page_title="Fraud Detection System", page_icon="🛡️",
                   layout="wide", initial_sidebar_state="expanded")

# --------------------------------------------------------------------------- #
# Styling
# --------------------------------------------------------------------------- #
st.markdown("""
<style>
:root{--card:#111827;--ink:#e5e7eb;--muted:#9ca3af;}
.hero{background:linear-gradient(135deg,#0f172a 0%,#1e3a8a 50%,#7c3aed 100%);
  color:#fff;padding:36px 32px;border-radius:20px;position:relative;overflow:hidden;
  box-shadow:0 20px 60px rgba(30,58,138,.35);margin-bottom:22px;}
.hero:before{content:"";position:absolute;inset:-40%;
  background:radial-gradient(circle at 20% 20%,rgba(255,255,255,.18),transparent 40%),
            radial-gradient(circle at 80% 80%,rgba(255,255,255,.12),transparent 40%);
  animation:spin 22s linear infinite;}
@keyframes spin{to{transform:rotate(360deg);}}
.hero h1{font-size:40px;margin:0 0 6px;letter-spacing:-.5px;}
.hero p{font-size:17px;opacity:.92;margin:0;max-width:840px;}
.badges span{display:inline-block;margin:14px 8px 0 0;padding:6px 12px;
  background:rgba(255,255,255,.14);border:1px solid rgba(255,255,255,.25);
  border-radius:999px;font-size:12px;}
.kpi{background:var(--card);color:var(--ink);border:1px solid #1f2937;border-radius:16px;
  padding:18px 20px;height:100%;transition:transform .25s ease,box-shadow .25s ease;}
.kpi:hover{transform:translateY(-4px);box-shadow:0 12px 28px rgba(96,165,250,.18);}
.kpi .lbl{color:var(--muted);font-size:12px;text-transform:uppercase;letter-spacing:1.4px;}
.kpi .val{font-size:30px;font-weight:700;margin-top:6px;}
.kpi .sub{color:var(--muted);font-size:12px;margin-top:4px;}
.verdict{padding:22px 24px;border-radius:18px;color:#fff;font-weight:700;
  display:flex;align-items:center;gap:16px;animation:pop .5s ease;}
.verdict.ok{background:linear-gradient(135deg,#065f46,#10b981);box-shadow:0 10px 30px rgba(16,185,129,.35);}
.verdict.bad{background:linear-gradient(135deg,#7f1d1d,#ef4444);box-shadow:0 10px 30px rgba(239,68,68,.35);}
.verdict .emoji{font-size:40px;}
@keyframes pop{from{transform:scale(.92);opacity:0;}to{transform:scale(1);opacity:1;}}
.pill{display:inline-block;padding:3px 10px;border-radius:999px;font-size:11px;
  background:#111827;color:#93c5fd;border:1px solid #1f2937;margin-right:6px;}
footer{visibility:hidden;}
</style>
""", unsafe_allow_html=True)

# --------------------------------------------------------------------------- #
# Model loading
# --------------------------------------------------------------------------- #
@st.cache_resource(show_spinner="Loading model bundle...")
def load_bundle(path: str):
    try:
        b = joblib.load(path)
    except FileNotFoundError:
        return None, f"Model file not found: {path}"
    except Exception as exc:
        return None, f"Could not load the model file ({type(exc).__name__}: {exc})"
    if not isinstance(b, dict) or "scorers" not in b:
        return None, "This bundle is from an older notebook. Re-run Fraud-Detection.ipynb."
    return b, None

bundle, load_error = load_bundle(str(BUNDLE_PATH))

def get(obj: Any, key: str, default: Any = None):
    return obj[key] if isinstance(obj, dict) and key in obj else default

def kpi(col, label, value, sub=""):
    col.markdown(f'<div class="kpi"><div class="lbl">{label}</div>'
                 f'<div class="val">{value}</div><div class="sub">{sub}</div></div>',
                 unsafe_allow_html=True)

# --------------------------------------------------------------------------- #
# Hero
# --------------------------------------------------------------------------- #
st.markdown("""
<div class="hero">
  <h1>🛡️ Fraud Detection System</h1>
  <p>End-to-end ML on the IEEE-CIS / Vesta e-commerce dataset: time-ordered split,
  450+ engineered features, LightGBM + XGBoost + CatBoost ensemble, calibrated
  probabilities, leakage-tested, with live and batch scoring.</p>
  <div class="badges">
    <span>🐍 Python</span><span>⚡ LightGBM</span><span>🚀 XGBoost</span>
    <span>🐱 CatBoost</span><span>🎯 Optuna</span><span>📊 Streamlit + Plotly</span>
    <span>🧪 Leakage-tested</span>
  </div>
</div>
""", unsafe_allow_html=True)

# --------------------------------------------------------------------------- #
# KPI row
# --------------------------------------------------------------------------- #
if bundle is not None:
    meta = bundle["meta"]
    best = None
    try:
        m = pd.DataFrame(bundle["metrics"])
        ens = m[m["Model"].str.contains("Ensemble", case=False) &
                m["Operating point"].str.contains("F1", case=False)]
        best = ens.iloc[0] if len(ens) else m.sort_values("PR-AUC", ascending=False).iloc[0]
    except Exception:
        pass
    c1, c2, c3, c4 = st.columns(4)
    n_total = meta.get("n_train", 0) + meta.get("n_val", 0) + meta.get("n_test", 0)
    kpi(c1, "Transactions", f"{n_total:,}", f"Fraud rate {100*meta.get('fraud_rate_train',0):.2f}%")
    kpi(c2, "Features", f"{meta.get('n_features_all','?')}",
        f"{meta.get('n_features_selected','?')} used by full models")
    if best is not None:
        kpi(c3, "Test ROC-AUC", f"{best['ROC-AUC']:.3f}", str(best['Model']))
        kpi(c4, "Test PR-AUC", f"{best['PR-AUC']:.3f}", "best operating point")
    else:
        kpi(c3, "Models", "5 + ensemble", "LR · RF · LGBM · XGB · CatBoost")
        kpi(c4, "Split", "70/15/15", "time-ordered")
else:
    st.warning(load_error)

st.markdown("")

# --------------------------------------------------------------------------- #
# Navigation
# --------------------------------------------------------------------------- #
page = st.sidebar.radio(
    "Navigate",
    ["🏠 Overview", "📈 Data Insights", "🧪 Model Performance", "🎯 Live Scoring", "📁 Batch Scoring", "👩‍💻 About"],
)

def require_bundle():
    if bundle is None:
        st.error(f"❌ {load_error}")
        st.info("Re-run **Fraud-Detection.ipynb**; it writes `artifacts/fraud_bundle.joblib` next to this file.")
        st.stop()

def threshold_value(model_name: str, key: str) -> float:
    thr = get(bundle, "thresholds", {})
    row = thr.get(model_name, {}) if isinstance(thr, dict) else {}
    return float(row.get(key, 0.5))

# --------------------------------------------------------------------------- #
# Overview
# --------------------------------------------------------------------------- #
if page == "🏠 Overview":
    left, right = st.columns([1.2, 1])
    with left:
        st.subheader("📌 The problem")
        st.write("Only ~3.5% of transactions are fraudulent, so a model that predicts 'legit' every "
                 "time is 96.5% accurate and useless. The goal is to rank risky transactions so a small "
                 "review team catches most fraud while flagging as few genuine payments as possible.")
        st.subheader("🎯 Approach")
        st.markdown(
            "- **Time-ordered split** by `TransactionDT` (train on the past, test on the future)\n"
            "- **450+ engineered features**: time, e-mail / browser / OS parts, leave-one-out frequency "
            "counts, client (card + address) aggregates\n"
            "- **LightGBM + XGBoost + CatBoost**, Optuna-tuned on PR-AUC, rank-blended ensemble\n"
            "- **Isotonic calibration** on validation → real probabilities\n"
            "- **Class weights + a tuned threshold** (no SMOTE)")
    with right:
        st.subheader("📂 Dataset")
        st.markdown(
            "| Detail | Info |\n|---|---|\n"
            "| Source | Kaggle — IEEE-CIS (Vesta) |\n"
            "| Rows | 590,540 transactions |\n"
            "| Raw columns | 434 |\n"
            "| Target | `isFraud` (binary) |\n"
            "| Fraud rate | ~3.5% |")
        st.subheader("🧱 Pipeline")
        st.markdown("Load → time-split → features (fit on train only) → baselines → ablation + top-K → "
                    "Optuna → ensemble → calibration → thresholds on val → test → bundle → serve.")

# --------------------------------------------------------------------------- #
# Data Insights (from bundle["eda"])
# --------------------------------------------------------------------------- #
elif page == "📈 Data Insights":
    require_bundle()
    eda = get(bundle, "eda", {})
    if not eda:
        st.info("No EDA tables saved in this bundle yet. Add the `bundle['eda']` exports from the "
                "notebook (section 4) and re-run to see fraud-by-hour, amount distributions and the "
                "riskiest e-mail domains here.")
    else:
        if "class_balance" in eda:
            cb = pd.Series(eda["class_balance"], name="count").rename_axis("isFraud").reset_index()
            cb["isFraud"] = cb["isFraud"].map({0: "Legit", 1: "Fraud"}).fillna(cb["isFraud"])
            st.plotly_chart(px.bar(cb, x="isFraud", y="count", color="isFraud",
                            color_discrete_sequence=["#60a5fa", "#ef4444"], title="Class balance"),
                            width="stretch")
        if "fraud_by_hour" in eda:
            s = pd.Series(eda["fraud_by_hour"]).sort_index()
            fig = px.line(x=s.index, y=s.values, markers=True,
                          labels={"x": "Hour of day", "y": "Fraud rate"}, title="Fraud rate by hour")
            fig.update_traces(line=dict(width=3))
            st.plotly_chart(fig, width="stretch")
        c1, c2 = st.columns(2)
        if "fraud_by_dow" in eda:
            s = pd.Series(eda["fraud_by_dow"]).sort_index()
            c1.plotly_chart(px.bar(x=s.index, y=s.values, color=s.values, color_continuous_scale="Reds",
                            labels={"x": "Day of week", "y": "Fraud rate"}, title="Fraud rate by day"),
                            width="stretch")
        if "amt_hist" in eda:
            h = pd.DataFrame(eda["amt_hist"])
            c2.plotly_chart(px.bar(h, x="bin", y="count", color="isFraud", barmode="overlay",
                            color_discrete_sequence=["#60a5fa", "#ef4444"],
                            title="Transaction amount (log-binned)"), width="stretch")
        if "fraud_by_email" in eda:
            d = pd.DataFrame(eda["fraud_by_email"]).sort_values("fraud_rate", ascending=False).head(15)
            st.plotly_chart(px.bar(d, x="fraud_rate", y="domain", orientation="h", color="fraud_rate",
                            color_continuous_scale="Reds", title="Riskiest purchaser e-mail domains"),
                            width="stretch")

# --------------------------------------------------------------------------- #
# Model Performance
# --------------------------------------------------------------------------- #
elif page == "🧪 Model Performance":
    require_bundle()
    meta = bundle["meta"]
    metrics = pd.DataFrame(bundle["metrics"])
    st.subheader("📊 Test-set performance")
    st.caption(f"Evaluated on the most recent {meta.get('n_test',0):,} transactions — never used for "
               "training, tuning or threshold selection.")

    point = st.radio("Operating point", list(metrics["Operating point"].unique()), horizontal=True)
    view = metrics[metrics["Operating point"] == point].sort_values("PR-AUC", ascending=False)
    num_cols = ["Threshold", "ROC-AUC", "PR-AUC", "F1", "Precision", "Recall"]
    st.dataframe(
        view[["Model"] + num_cols + ["TP", "FP", "FN", "TN"]],
        column_config={c: st.column_config.NumberColumn(format="%.4f") for c in num_cols},
        hide_index=True, width="stretch")

    fig = px.bar(view, x="Model", y=["F1", "Precision", "Recall", "ROC-AUC"], barmode="group",
                 title=f"Test metrics ({point})",
                 color_discrete_sequence=["#60a5fa", "#34d399", "#f59e0b", "#a78bfa"])
    fig.update_yaxes(range=[0, 1])
    st.plotly_chart(fig, width="stretch")

    curves = get(bundle, "curves", {})
    c1, c2 = st.columns(2)
    if "pr" in curves:
        pr = pd.DataFrame(curves["pr"])
        c1.plotly_chart(px.area(pr, x="recall", y="precision", color="model",
                        title="Precision–Recall curves (test)"), width="stretch")
    if "roc" in curves:
        roc = pd.DataFrame(curves["roc"])
        fig = px.line(roc, x="fpr", y="tpr", color="model", title="ROC curves (test)")
        fig.add_shape(type="line", x0=0, y0=0, x1=1, y1=1, line=dict(dash="dot"))
        c2.plotly_chart(fig, width="stretch")

    if "pr" in curves:
        st.subheader("🎚️ Live threshold explorer")
        pr = pd.DataFrame(curves["pr"])
        models = sorted(pr["model"].unique())
        default_idx = models.index("Ensemble") if "Ensemble" in models else 0
        model = st.selectbox("Model", models, index=default_idx)
        prm = pr[pr["model"] == model]
        thr = st.slider("Threshold", float(prm["threshold"].min()), float(prm["threshold"].max()),
                        threshold_value(model, "f1"), step=0.001)
        row = prm.iloc[(prm["threshold"] - thr).abs().argmin()]
        f1 = 2 * row["precision"] * row["recall"] / max(row["precision"] + row["recall"], 1e-9)
        k1, k2, k3 = st.columns(3)
        kpi(k1, "Precision", f"{row['precision']:.3f}")
        kpi(k2, "Recall", f"{row['recall']:.3f}")
        kpi(k3, "F1", f"{f1:.3f}")

    imp = get(bundle, "importance", {})
    if imp:
        st.subheader("⭐ Top features (share of total gain)")
        s = pd.Series(imp).sort_values().tail(20)
        st.plotly_chart(px.bar(x=s.values, y=s.index, orientation="h", color=s.values,
                        color_continuous_scale="Blues", labels={"x": "gain", "y": ""}),
                        width="stretch")

# --------------------------------------------------------------------------- #
# Live Scoring
# --------------------------------------------------------------------------- #
elif page == "🎯 Live Scoring":
    require_bundle()
    builder = bundle["builder"]
    model_name = bundle["demo_model"]
    scorer = bundle["scorers"][model_name]

    st.subheader("🎯 Live transaction scoring")
    st.info(f"This form uses the **{model_name}** model (only the "
            f"{bundle['meta'].get('n_features_compact','few')} fields you can type). "
            "For full accuracy use **Batch Scoring** with the original CSV columns.")

    def level_select(label, col, default, key, upper=False):
        options = [None] + list(builder.cat_levels_[col]) + [ff.OTHER_LEVEL]
        idx = options.index(default) if default in options else 0
        return st.selectbox(label, options, index=idx, key=key,
                            format_func=lambda v: "Unknown" if v is None else (v.upper() if upper else v))

    with st.form("live"):
        c1, c2, c3 = st.columns(3)
        with c1:
            st.markdown("##### 💳 Transaction")
            amount = st.number_input("Amount (USD)", min_value=0.0, value=120.0, step=10.0)
            hour = st.slider("Hour of day", 0, 23, 14)
            product = level_select("Product code", "ProductCD", "w", "product", upper=True)
            device = level_select("Device type", "DeviceType", None, "device")
            dist1 = st.number_input("Distance (dist1)", min_value=0.0, value=0.0, step=1.0)
        with c2:
            st.markdown("##### 🏦 Card")
            card1 = st.number_input("card1", min_value=0, value=9500, step=1)
            card2 = st.number_input("card2", min_value=0.0, value=321.0, step=1.0)
            card3 = st.number_input("card3", min_value=0.0, value=150.0, step=1.0)
            card4 = level_select("Card network", "card4", "visa", "card4")
            card5 = st.number_input("card5", min_value=0.0, value=226.0, step=1.0)
            card6 = level_select("Card type", "card6", "debit", "card6")
        with c3:
            st.markdown("##### 📍 Address & e-mail")
            addr1 = st.number_input("addr1 (region)", min_value=0.0, value=299.0, step=1.0)
            addr2 = st.number_input("addr2 (country)", min_value=0.0, value=87.0, step=1.0)
            p_email = level_select("Purchaser e-mail domain", "P_emaildomain", "gmail.com", "pemail")
            r_email = level_select("Recipient e-mail domain", "R_emaildomain", None, "remail")

        target_recall = bundle.get("target_recall", 0.80)
        thr_mode = st.radio("Decision threshold",
                            ["Balanced (max F1)", f"High recall (≥ {target_recall:.0%})"], horizontal=True)
        thr_key = "f1" if thr_mode.startswith("Balanced") else "recall"
        submitted = st.form_submit_button("🚀 Score this transaction", width="stretch")

    if submitted:
        threshold = threshold_value(model_name, thr_key)
        row = pd.DataFrame([{
            "TransactionAmt": amount, "hour": hour, "ProductCD": product, "DeviceType": device,
            "dist1": dist1 if dist1 > 0 else np.nan,
            "card1": card1, "card2": card2, "card3": card3, "card4": card4, "card5": card5, "card6": card6,
            "addr1": addr1, "addr2": addr2, "P_emaildomain": p_email, "R_emaildomain": r_email,
        }])
        X = builder.transform(row)
        score = float(np.ravel(scorer.predict(X))[0])
        bad = score >= threshold

        st.markdown(
            f'<div class="verdict {"bad" if bad else "ok"}">'
            f'<div class="emoji">{"🚨" if bad else "✅"}</div>'
            f'<div><div style="font-size:22px">{"FRAUD likely" if bad else "LEGITIMATE"}</div>'
            f'<div style="opacity:.9;font-weight:500">Score {score:.4f} · threshold {threshold:.4f}'
            f'</div></div></div>', unsafe_allow_html=True)

        gauge = go.Figure(go.Indicator(
            mode="gauge+number", value=score * 100, number={"suffix": "%"},
            gauge={"axis": {"range": [0, 100]},
                   "bar": {"color": "#ef4444" if bad else "#10b981"},
                   "steps": [{"range": [0, threshold * 100], "color": "#dcfce7"},
                             {"range": [threshold * 100, 100], "color": "#fee2e2"}]},
            title={"text": "Risk score"}))
        gauge.update_layout(height=260, margin=dict(l=20, r=20, t=40, b=10))
        st.plotly_chart(gauge, width="stretch")
        _ = st.snow() if bad else st.balloons()

        with st.expander("🔍 Feature values used by the model"):
            cols = [c for c in bundle["meta"].get("compact_feature_names", list(X.columns)) if c in X.columns]
            feature_values = X[cols].iloc[0]
            numeric_values = pd.to_numeric(feature_values, errors="coerce").dropna()
            if not numeric_values.empty:
                st.plotly_chart(px.bar(x=numeric_values.values, y=numeric_values.index, orientation="h",
                                color=numeric_values.values, color_continuous_scale="RdBu_r",
                                labels={"x": "value", "y": ""}), width="stretch")
            categorical_values = feature_values.loc[
                ~feature_values.index.isin(numeric_values.index)
            ].dropna()
            if not categorical_values.empty:
                st.dataframe(categorical_values.rename_axis("Feature").rename("Value").to_frame(),
                             width="stretch", hide_index=False)

# --------------------------------------------------------------------------- #
# Batch Scoring
# --------------------------------------------------------------------------- #
elif page == "📁 Batch Scoring":
    require_bundle()
    st.subheader("📁 Score a CSV with the full models")
    st.caption("Upload a CSV with the original IEEE-CIS columns. Identity columns are optional; "
               "missing fields are treated as 'unknown'.")
    up = st.file_uploader("CSV file", type=["csv"])
    model_names = list(bundle["scorers"].keys())
    model_choice = st.selectbox("Model", model_names,
                                index=model_names.index("Ensemble") if "Ensemble" in model_names else 0)
    target_recall = bundle.get("target_recall", 0.80)
    thr_mode = st.radio("Threshold", ["Balanced (max F1)", f"High recall (≥ {target_recall:.0%})"],
                        horizontal=True)
    thr_key = "f1" if thr_mode.startswith("Balanced") else "recall"
    threshold = threshold_value(model_choice, thr_key)

    if up is not None:
        raw = pd.read_csv(up)
        X = bundle["builder"].transform(raw)
        scores = np.ravel(bundle["scorers"][model_choice].predict(X))
        out = raw.copy()
        out["fraud_score"] = scores
        out["flagged"] = (scores >= threshold).astype(int)
        k1, k2, k3 = st.columns(3)
        kpi(k1, "Rows scored", f"{len(out):,}")
        kpi(k2, "Flagged", f"{int(out['flagged'].sum()):,}", f"{100*out['flagged'].mean():.2f}% of rows")
        kpi(k3, "Mean score", f"{scores.mean():.4f}")

        fig = px.histogram(out, x="fraud_score", nbins=50, color="flagged",
                           color_discrete_sequence=["#60a5fa", "#ef4444"], title="Score distribution")
        fig.add_vline(x=threshold, line_dash="dash", line_color="black",
                      annotation_text=f"threshold {threshold:.3f}")
        st.plotly_chart(fig, width="stretch")
        st.dataframe(out.sort_values("fraud_score", ascending=False).head(50),
                     width="stretch", hide_index=True)
        st.download_button("⬇️ Download scored CSV", out.to_csv(index=False).encode(),
                           file_name="scored.csv", mime="text/csv", width="stretch")

# --------------------------------------------------------------------------- #
# About
# --------------------------------------------------------------------------- #
elif page == "👩‍💻 About":
    st.subheader("Built by Anami James")
    st.markdown(
        "- **Repo:** [github.com/Anamijames/MultiModel-Fraud-Detection-System]"
        "(https://github.com/Anamijames/MultiModel-Fraud-Detection-System)\n"
        "- **LinkedIn:** https://www.linkedin.com/in/anami-james-a-9bb092333/\n"
        "- **Stack:** Python · pandas · scikit-learn · LightGBM · XGBoost · CatBoost · Optuna · Streamlit · Plotly")
    if bundle is not None:
        meta = bundle["meta"]
        st.caption(f"Bundle schema v{get(bundle,'schema_version','?')} · "
                   f"commit {str(get(bundle,'commit_sha','?'))[:7]} · "
                   f"trained on {meta.get('n_train',0):,} rows · "
                   f"{meta.get('n_features_all','?')} engineered features.")

st.markdown("<br><div style='text-align:center;color:#6b7280;font-size:12px'>"
            "© 2026 Anami James · Fraud Detection System v3 · "
            "<span class='pill'>demo, not a production risk engine</span></div>",
            unsafe_allow_html=True)