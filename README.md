# Fraud Detection System

Fraud detection on the IEEE-CIS / Vesta e-commerce dataset: a leakage-free training notebook, a shared feature module, and a Streamlit app. Docker + FastAPI can reuse the same module and model bundle.

## Files

| File | Purpose |
|---|---|
| `Fraud-Detection.ipynb` | End-to-end training, tuning, evaluation; writes `artifacts/fraud_bundle.joblib` |
| `fraud_features.py` | Data loading, feature engineering (`FeatureBuilder`) and scoring helpers - used by notebook, app and the future API |
| `app.py` | Streamlit app (introduction, model performance, live scoring) |
| `artifacts/fraud_bundle.joblib` | Created by the notebook: feature builder + LightGBM + XGBoost + thresholds + test metrics |
| `transaction.csv`, `identity.csv` | Raw Kaggle data (needed only for training; keep them in Git LFS or out of git) |
| `requirements.txt` | Pinned, tested package versions |

## How the pipeline works

1. **Time-based split** by `TransactionDT`: 70 % train / 15 % validation / 15 % test.
2. **Features** (about 32, all obtainable at payment time): raw card / address / counter / timing fields, e-mail and device categories, plus `amt_log`, `amt_cents`, `hour`, `email_match` and training-set frequency features. Missing values stay `NaN`; categoricals use fixed category lists. Everything is fit on the training split only.
3. **Models**: Logistic Regression and Random Forest baselines, plus **LightGBM** and **XGBoost** tuned with Optuna (objective: PR-AUC on validation, early stopping). Imbalance is handled with `scale_pos_weight` (tuned) and a tuned decision threshold - no SMOTE.
4. **Thresholds** are chosen on validation: *max-F1* and *recall >= 80 %* operating points. Test metrics are reported for both.
5. **KMeans check**: the notebook tests whether a KMeans cluster feature helps and reports the difference; it is not used unless it clearly improves PR-AUC.
6. **One bundle** is saved and round-trip tested (reloaded scores must equal in-memory scores).

## Run

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows   (Linux/macOS: source .venv/bin/activate)
pip install -r requirements.txt

# 1) train (put transaction.csv and identity.csv in this folder first)
jupyter notebook Fraud-Detection.ipynb      # Run All

# 2) app
streamlit run app.py
```

Notebook settings can be overridden with environment variables: `DATA_DIR`, `ARTIFACT_DIR`, `N_TRIALS` (Optuna trials per model, default 20), `SAMPLE_ROWS` (use only the first N rows for a quick run).

> `transaction.csv` is stored with Git LFS. If it is a ~130-byte text file starting with `version https://git-lfs...`, run `git lfs pull` (or download the Kaggle file) before training.

## Notes

* The app is a demo, not a production risk engine. The score ranks risk; it is not a calibrated probability.
* Vesta anonymises many fields (card*, addr*, C*, D*, dist1), so the labels in the app are approximate.
* Pickled models depend on library versions: keep `requirements.txt` pinned (the bundle records the versions it was trained with).
* Retrain with `Run All` after changing `fraud_features.py`; the app and any API must use the same module and bundle.
