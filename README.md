# Fraud Detection System

Fraud detection on the IEEE-CIS / Vesta e-commerce dataset: a leakage-free training notebook, a shared feature module and a Streamlit app. Docker + FastAPI can reuse the same module and model bundle.

## Files

| File | Purpose |
|---|---|
| `Fraud-Detection.ipynb` | End-to-end training, tuning, evaluation; writes `artifacts/fraud_bundle.joblib` |
| `fraud_features.py` | Data loading, feature engineering (`FeatureBuilder`), scorers, ensemble and batch scoring - used by notebook, app and the future API |
| `app.py` | Streamlit app: introduction, model performance, live form, batch CSV scoring |
| `artifacts/fraud_bundle.joblib` | Created by the notebook: feature builder, LightGBM, XGBoost, CatBoost, ensemble, compact model, thresholds, metrics, sample rows |
| `transaction.csv`, `identity.csv` | Raw Kaggle data (needed only for training; keep in Git LFS or out of git) |
| `requirements.txt` | Pinned, tested package versions |

## How the pipeline works

1. **Time-based split** by `TransactionDT`: 70 % train / 15 % validation / 15 % test.
2. **Features** - all 434 columns plus engineered ones: hour and day of week, e-mail provider / suffix, browser / OS family, device vendor, frequency counts (leave-one-out on training rows), and **client (UID) aggregates** (transactions per client, average amount, amount relative to it). Missing values stay `NaN`; categoricals use fixed category lists. Everything is fit on the training split only.
3. **Baselines** (Logistic Regression, Random Forest) on the 32-feature compact set.
4. **Ablation + selection**: LightGBM on compact / wide / wide + client features. The client features are kept only if they improve *validation* PR-AUC. The top `TOP_K` features by gain feed the final models.
5. **Tuned boosters**: LightGBM and XGBoost (Optuna, PR-AUC objective, fast learning rate on half the rows, then a slow-learning-rate refit), CatBoost, and a **rank-blended ensemble** whose weights are chosen on validation.
6. **Thresholds** are chosen on validation: *max-F1* and *recall >= 80 %* operating points; test metrics are reported for both.
7. **One bundle** is saved and round-trip tested (reloaded scores must equal in-memory scores).

The live form uses a **compact LightGBM** (only fields you can type). The **Batch Scoring** page scores uploaded CSVs with the original columns using the full models and the ensemble.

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

Quick dry run (about 15 minutes) before committing to the full run:

```bash
# Windows PowerShell:  $env:SAMPLE_ROWS=150000; $env:N_TRIALS_LGBM=3; $env:N_TRIALS_XGB=3; $env:USE_CATBOOST=0
SAMPLE_ROWS=150000 N_TRIALS_LGBM=3 N_TRIALS_XGB=3 USE_CATBOOST=0 jupyter notebook Fraud-Detection.ipynb
```

Settings (environment variables): `DATA_DIR`, `ARTIFACT_DIR`, `SAMPLE_ROWS`, `N_TRIALS_LGBM` (12), `N_TRIALS_XGB` (8), `TUNE_FRAC` (0.5), `TOP_K` (200), `USE_CATBOOST` (1), `CATBOOST_ITERS` (2000).

> `transaction.csv` is stored with Git LFS. If it is a ~130-byte text file starting with `version https://git-lfs...`, run `git lfs pull` (or download the Kaggle file) before training.

## Notes

* The score ranks risk; it is not a calibrated probability.
* If `artifacts/fraud_bundle.joblib` exceeds 100 MB (GitHub's limit), track it with Git LFS or train with `USE_CATBOOST=0` / smaller `TOP_K`.
* Pickled models depend on library versions: keep `requirements.txt` pinned.
* Retrain with *Run All* after changing `fraud_features.py`; the app and any API must use the same module and bundle.
* The app is a demo, not a production risk engine. Vesta anonymises many fields, so form labels are approximate.
