<div align="center">

# 🛡️ Multi-Model Fraud Detection System

### Catching card fraud before it clears, with honest numbers you can trust.

[![Live Demo](https://img.shields.io/badge/▶_Live_Demo-Streamlit-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)](https://multimodel-fraud-detection-system.streamlit.app/)
[![Python](https://img.shields.io/badge/Python-3.11+-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![LightGBM](https://img.shields.io/badge/LightGBM-4.6-2E8B57?style=for-the-badge)](https://lightgbm.readthedocs.io/)
[![XGBoost](https://img.shields.io/badge/XGBoost-3.2-EC6B23?style=for-the-badge)](https://xgboost.readthedocs.io/)
[![CatBoost](https://img.shields.io/badge/CatBoost-1.2-F5C518?style=for-the-badge)](https://catboost.ai/)
[![Optuna](https://img.shields.io/badge/Optuna-tuned-5B8DEF?style=for-the-badge)](https://optuna.org/)

**Time-ordered evaluation · Leakage-safe features · 3 boosted models + ensemble · Live and batch scoring**

[**Try the live app**](https://multimodel-fraud-detection-system.streamlit.app/) · [How it works](#-system-architecture) · [Why I made each choice](#-design-decisions-the-why) · [Run it yourself](#-run-it-yourself)

</div>

---

## 📖 Table of contents

1. [What is this project?](#-what-is-this-project)
2. [Results at a glance](#-results-at-a-glance)
3. [Try the app](#-try-the-app-in-2-minutes)
4. [System architecture](#-system-architecture)
5. [The data](#-the-data)
6. [How leakage is prevented](#-how-data-leakage-is-prevented)
7. [Feature engineering](#-feature-engineering)
8. [Modelling pipeline](#-modelling-pipeline)
9. [Design decisions: the "why"](#-design-decisions-the-why)
10. [Detailed results](#-detailed-results)
11. [How the code is organised](#-how-the-code-is-organised)
12. [Repository layout](#-repository-layout)
13. [Run it yourself](#-run-it-yourself)
14. [Limitations (honest ones)](#-limitations-honest-ones)
15. [Roadmap](#-roadmap)
16. [Glossary for non-coders](#-glossary-for-non-coders)

---

## 🧭 What is this project?

**The problem, in plain English.**
Every time someone pays online, a company has to decide in a split second: *is this a real customer, or a thief using a stolen card?*
Fraud is rare, only about **3.5 in every 100** payments in this data, so it is like finding needles in a haystack. A bank cannot manually check every payment, and blocking real customers by mistake is also costly and annoying.

**What this project does.**
It teaches a computer to give every payment a **risk score** from 0 to 1, so a small review team can look at the riskiest payments first.

**An analogy.**
Think of an airport security officer. They cannot search every bag, so they learn which signals matter (a one-way ticket paid in cash, a last-minute booking) and search the riskiest bags first. This project is the same idea for payments: the "signals" are things like *how much*, *what time*, *which card*, *what e-mail address*, *what device*, and *how this card normally behaves*.

**What makes this version trustworthy.**
Many fraud tutorials show amazing numbers because they accidentally let the model "peek" at the future (this is called **data leakage**). This project is built to avoid that: the model is trained on the **past** and graded on the **future**, exactly like real life. The scores below are lower than the flashy ones you see online, and that is on purpose, because they are honest.

| | |
|---|---|
| 📦 **Dataset** | [IEEE-CIS Fraud Detection](https://www.kaggle.com/c/ieee-fraud-detection) (Kaggle, provided by Vesta): **590,540** real e-commerce transactions |
| 🤖 **Models** | Logistic Regression, Random Forest (baselines) · **LightGBM, XGBoost, CatBoost** (main) · rank-blended **Ensemble** |
| 🖥️ **App** | Streamlit dashboard with insights, model performance, live scoring and CSV batch scoring |
| 🎯 **Goal** | Rank transactions by risk so reviewers catch the most fraud with the fewest false alarms |

---

## 🏆 Results at a glance

Evaluated on the **most recent 15% of transactions (88,581 payments, 3,083 of them fraud)**, which the models never saw during training, tuning or threshold selection.

| Metric | Result | What it means in plain words |
|---|:---:|---|
| **ROC-AUC** | **0.913** | Given one fraud and one legit payment, the model ranks the fraud as riskier about 91% of the time |
| **PR-AUC** | **0.562** | The key score for rare events (a random guess would score about 0.035) |
| **Precision** | **56%** | When the alarm rings, it is real fraud 56% of the time |
| **Recall** | **51%** | It catches about half of all fraud at this setting |
| **Best single model** | **LightGBM** | The ensemble ended up using 100% LightGBM (see [why](#-design-decisions-the-why)) |

> 💡 **Why not just report accuracy?** A model that says "everything is legit" would be **96.5% accurate** and catch **zero** fraud. Accuracy hides the problem, so this project judges models by **PR-AUC, precision and recall** instead.

**Two ways to use the same model.** You pick how aggressive it should be:

| Setting | Fraud caught | Real customers wrongly flagged | Use it when |
|---|:---:|:---:|---|
| ⚖️ **Balanced** (best F1) | 1,585 of 3,083 (**51%**) | 1,234 of 85,498 (**1.4%**) | Reviewers are limited, so each alert must be worth their time |
| 🚨 **High recall** | 2,356 of 3,083 (**76%**) | 8,097 of 85,498 (**9.5%**) | Missing fraud is very expensive and you can afford more reviews |

---

## 🎮 Try the app in 2 minutes

👉 **[multimodel-fraud-detection-system.streamlit.app](https://multimodel-fraud-detection-system.streamlit.app/)**

| Page | What you can do there |
|---|---|
| 🏠 **Overview** | See the problem, the approach, the dataset and the headline numbers |
| 📊 **Data insights** | See when and how fraud happens: by hour, by amount, by e-mail domain |
| 📈 **Model performance** | Compare every model, drag a **threshold slider** to see the precision/recall trade-off, see which features matter most |
| 🧪 **Live scoring** | Click **"Fraud the model flags"** or **"Typical legitimate"** to load a real example, or type your own and see a verdict plus **why** the model decided that |
| 📁 **Batch scoring** | Upload a CSV (or use the built-in sample) and score many transactions with the full models |
| ℹ️ **About** | Limitations and links |

> ⚠️ The built-in sample of 500 transactions is deliberately **30% fraud** (real life is about 3.5%), so precision looks much better there than it would in production. Use the *Model performance* page for the honest numbers.

---

## 🏗️ System architecture

### The big picture

```mermaid
flowchart TB
    subgraph DATA["📦 Raw data (Kaggle / Vesta)"]
        direction LR
        T["transaction.csv<br/>590,540 rows"]
        I["identity.csv<br/>device and browser info"]
    end

    subgraph TRAIN["🧪 Training notebook: Fraud-Detection.ipynb"]
        direction LR
        M["Merge on TransactionID"] --> S["Sort by time and split<br/>70 / 15 / 15"]
        S --> F["FeatureBuilder<br/>fit on TRAIN only"]
        F --> B["Baselines<br/>LogReg, Random Forest"]
        F --> A["Ablation and top-200<br/>feature selection"]
        A --> G["LightGBM, XGBoost, CatBoost<br/>tuned with Optuna"]
        G --> E["Rank-blended Ensemble"]
        E --> TH["Pick thresholds<br/>on VALIDATION"]
        TH --> TE["Score TEST once"]
    end

    subgraph ART["🎁 One bundle: artifacts/fraud_bundle.joblib"]
        BU["feature builder · 5 scorers<br/>thresholds · metrics · curves<br/>sample rows"]
    end

    subgraph APP["🖥️ Streamlit app: app.py"]
        direction TB
        L["Live scoring<br/>compact LightGBM, 32 fields"]
        BA["Batch scoring<br/>full models, ~200 features"]
        P["Insights and performance pages"]
    end

    FM["🧩 fraud_features.py<br/>shared code"]

    T --> M
    I --> M
    TE --> BU
    BU --> L
    BU --> BA
    BU --> P
    FM -.used by.-> F
    FM -.used by.-> L
    FM -.used by.-> BA

    style DATA fill:none,stroke:#60a5fa,stroke-dasharray:4 4
    style TRAIN fill:none,stroke:#8b7cf6,stroke-dasharray:4 4
    style ART fill:none,stroke:#5eead4,stroke-dasharray:4 4
    style APP fill:none,stroke:#f472b6,stroke-dasharray:4 4
    classDef data fill:#1e293b,stroke:#60a5fa,color:#e2e8f0
    classDef train fill:#1e1b4b,stroke:#8b7cf6,color:#e2e8f0
    classDef art fill:#052e2b,stroke:#5eead4,color:#e2e8f0
    classDef app fill:#3b0a2a,stroke:#f472b6,color:#e2e8f0
    class T,I data
    class M,S,F,B,A,G,E,TH,TE train
    class BU art
    class L,BA,P app
```

**Read it left to right:** raw files → a training notebook that builds features and trains models → everything saved in **one file** → the app loads that file and serves predictions. The shared `fraud_features.py` is used in **both** training and the app, so the two can never disagree about how a feature is calculated.

### What happens when you score a transaction

```mermaid
sequenceDiagram
    autonumber
    actor U as 👤 User
    participant ST as 🖥️ Streamlit app
    participant FB as 🧩 FeatureBuilder
    participant MD as 🤖 Model
    participant TH as 🎚️ Threshold

    U->>ST: Fill in the form (Live) or upload a CSV (Batch)
    ST->>FB: Raw fields (amount, card, e-mail, hour, ...)
    Note over FB: Missing fields stay "unknown".<br/>Unseen categories become "other".
    FB->>MD: Model-ready features
    Note over MD: Live form uses the compact model (32 fields).<br/>Batch uses LightGBM, XGBoost, CatBoost or Ensemble.
    MD->>TH: Risk score between 0 and 1
    TH->>ST: LOW, MEDIUM or HIGH
    ST->>U: Verdict, risk meter and the top reasons behind it
```

Risk levels are relative to the model's decision threshold: **HIGH** at or above it, **MEDIUM** at half of it or more, **LOW** below that.

---

## 🗂️ The data

Two tables are joined on `TransactionID`. Only about a quarter of transactions have an identity record (device and browser details).

```mermaid
erDiagram
    TRANSACTION ||--o| IDENTITY : "TransactionID"
    TRANSACTION {
        int TransactionID PK
        int isFraud "target: 1 = fraud"
        int TransactionDT "seconds since a reference time"
        float TransactionAmt "amount in USD"
        string ProductCD "product code"
        string card1_to_card6 "card details"
        string addr1_addr2 "billing region and country"
        string P_emaildomain "purchaser e-mail domain"
        string R_emaildomain "recipient e-mail domain"
        float dist1_dist2 "distances"
        float C1_to_C14 "counting features (anonymised)"
        float D1_to_D15 "days since earlier events"
        string M1_to_M9 "match flags"
        float V1_to_V339 "Vesta engineered signals"
    }
    IDENTITY {
        int TransactionID FK
        float id_01_to_id_11 "numeric identity signals"
        string id_12_to_id_38 "network, OS, browser, screen"
        string DeviceType "mobile or desktop"
        string DeviceInfo "device model"
    }
```

| Fact | Value |
|---|---|
| Rows after merge | **590,540** transactions × **434** columns |
| Fraud rate | **3.499%** (about 1 in 29) |
| Time span | About 182 days |
| Columns that are mostly empty | Many identity columns are over 99% missing, so the model must handle missing values well |

> ℹ️ Vesta **anonymises** many columns (`V1–V339`, `C1–C14`, `D1–D15`, `card1–card6`). Nobody outside Vesta knows exactly what they mean, so labels in the app are approximate.

### What the trained bundle contains

```mermaid
flowchart TB
    BUNDLE["🎁 fraud_bundle.joblib<br/>about 36 MB"]
    BUNDLE --> B1["builder<br/>fitted FeatureBuilder"]
    BUNDLE --> B2["scorers<br/>Ensemble · LightGBM · XGBoost<br/>CatBoost · LightGBM compact"]
    BUNDLE --> B3["thresholds<br/>max-F1 and 80% recall<br/>per model"]
    BUNDLE --> B4["metrics, curves, ablation<br/>importance, EDA tables"]
    BUNDLE --> B5["sample_rows<br/>500 held-out transactions"]
    BUNDLE --> B6["meta<br/>row counts, best parameters<br/>blend weights, library versions"]
```

---

## 🔒 How data leakage is prevented

**Data leakage** means the model gets information during training that it would not have in real life, which makes the results look better than they really are. It is the most common reason fraud models fail after launch.

```mermaid
flowchart LR
    subgraph PAST["⏪ PAST: days 1 to 120"]
        TR["TRAIN 70%<br/>413,378 rows<br/>learn patterns"]
    end
    subgraph MID["⏯️ MIDDLE: days 120 to 152"]
        VA["VALIDATION 15%<br/>88,581 rows<br/>tune and choose thresholds"]
    end
    subgraph FUT["⏩ FUTURE: days 152 to 182"]
        TE["TEST 15%<br/>88,581 rows<br/>final exam, used once"]
    end
    TR --> VA --> TE
```

| Risk | What this project does about it |
|---|---|
| **Peeking at the future** | Data is **sorted by time** and split in order. The test set is always *later* than anything the model trained on. A random shuffle would flatter the scores and not reflect real use |
| **Learning from the exam** | Category lists, frequency counts and client statistics are **fitted on training rows only**, then just *applied* to validation and test |
| **A row counting itself** | On training rows, counts and averages are **leave-one-out**: a transaction is not allowed to count itself, so training rows look like unseen rows |
| **Tuning on the test set** | Early stopping, Optuna search, feature selection, blend weights and decision thresholds all use the **validation** set. The test set is only used to *report* results |
| **Training and app disagree** | One shared module, `fraud_features.py`, is used by the notebook and the app. A round-trip test reloads the bundle and checks the scores are **identical** |

---

## 🧱 Feature engineering

Raw columns are useful, but fraud hides in **behaviour**. The `FeatureBuilder` turns 434 raw columns into **461 features** (424 numeric + 37 categorical).

```mermaid
flowchart LR
    RAW["434 raw columns"] --> K["Kept as they are<br/>amounts, C, D, V, M, id columns<br/>missing values stay missing"]
    RAW --> TM["⏰ Time<br/>hour of day, day of week"]
    RAW --> AM["💵 Amount<br/>log of amount, cents part"]
    RAW --> EM["✉️ E-mail<br/>provider, suffix, do buyer and<br/>recipient match?"]
    RAW --> DV["📱 Device<br/>browser family, OS family,<br/>device vendor"]
    RAW --> FQ["🔢 Frequency counts<br/>how common is this card, address,<br/>e-mail, browser, device?"]
    RAW --> UID["👤 Client history (UID)<br/>transactions per client,<br/>client's average amount,<br/>amount vs that average"]
    K --> OUT["461 features"]
    TM --> OUT
    AM --> OUT
    EM --> OUT
    DV --> OUT
    FQ --> OUT
    UID --> OUT
    OUT --> SEL["Top 200 by importance<br/>(97.2% of total gain)"]
    OUT --> CMP["32 'form-friendly' fields<br/>for the live demo"]
```

### The "client" idea (the most valuable trick)

The data has no customer ID, so the project builds one: **a "client" = the same card + the same billing address.** A second version (UID2) also adds the *account start day*, worked out from the transaction time minus the "days since" column `D1`.

For each client, it measures:

| Feature | In plain words | Why it helps |
|---|---|---|
| `uid_cnt` | How many transactions this client has | Brand-new or unusually busy clients behave differently |
| `uid_amt_mean` | This client's average spend | Establishes what is "normal" for them |
| `uid_amt_ratio` | This payment ÷ their average | A payment 10× bigger than usual is suspicious |

> **Real-life analogy:** if your card normally buys $20 coffees and suddenly spends $900 on electronics at 3 a.m., your bank notices. These features give the model that same sense of "normal".

---

## 🤖 Modelling pipeline

```mermaid
flowchart TB
    S1["1️⃣ Baselines on 32 compact features<br/>Logistic Regression, Random Forest"] --> S2
    S2["2️⃣ Ablation study (LightGBM)<br/>A: 32 compact · B: all, no client · C: all + client"] --> S3
    S3{"Do client features<br/>help on VALIDATION?"}
    S3 -- yes --> S4["3️⃣ Keep them and select<br/>top 200 features by gain"]
    S3 -- no --> S4b["Drop them automatically"]
    S4b --> S4
    S4 --> S5["4️⃣ Optuna search<br/>fast learning rate, half the rows<br/>objective = PR-AUC"]
    S5 --> S6["5️⃣ Refit best settings<br/>slow learning rate, all rows<br/>early stopping on validation"]
    S6 --> M1["LightGBM"]
    S6 --> M2["XGBoost"]
    S4 --> M3["CatBoost<br/>native categoricals"]
    M1 --> EN["6️⃣ Rank-normalise each score<br/>and search blend weights<br/>on validation"]
    M2 --> EN
    M3 --> EN
    EN --> TH["7️⃣ Choose two thresholds<br/>on validation:<br/>max-F1 and recall at least 80%"]
    TH --> FIN["8️⃣ Report on TEST once<br/>and save the bundle"]
    S4 --> CM["Compact LightGBM<br/>for the live form"]
    CM --> TH
```

---

## 🧠 Design decisions: the "why"

Every choice below was made for a reason. This is the part to read if you want to understand *how I think*, not just *what I built*.

### Evaluation and data handling

| Decision | What I chose | Why | What I rejected |
|---|---|---|---|
| **How to split data** | By **time**: train on the past (70%), tune on the middle (15%), test on the future (15%) | A fraud model is always used on tomorrow's payments. Testing on shuffled data lets the model learn from the same fraud rings it is then graded on, so scores look great but fail in production | Random split |
| **Main metric** | **PR-AUC**, plus precision, recall and F1 | Fraud is 3.5% of data. PR-AUC focuses on how well the rare fraud class is found. Accuracy would reward a model that never flags anything | Accuracy (96.5% for a useless model) |
| **Imbalance handling** | **Class weights** (`scale_pos_weight`, tuned by Optuna) and a **tuned decision threshold** | Gives fraud more importance without changing the data. Keeps every training row real | **SMOTE**: it invents synthetic transactions, which mixes badly with categories, missing values and time order, and can blur the line between fraud and legit |
| **Missing values** | Left **empty** (NaN) | Many columns are 90%+ empty and *being empty is itself a signal* (for example, no device info). LightGBM, XGBoost and CatBoost handle it natively | Filling with averages, which erases that signal |
| **Categories** | Keep the **30 most common values** per column; everything else (and anything new at prediction time) becomes `"other"` | Keeps the model stable and prevents crashes when a new e-mail domain or device appears | One-hot encoding hundreds of values, which is huge and sparse |
| **Thresholds** | Chosen on **validation**, reported on **test** | If I picked the threshold on the test set, I would be grading my own homework | Choosing the best-looking threshold on test |

### Features

| Decision | What I chose | Why |
|---|---|---|
| **Use all 434 columns** | v2 used only 27. v3 uses everything for the strong models | The earlier version was held back by *features*, not by the models. Throwing away `V`, `C`, `D`, `M` and `id` columns removed most of the signal |
| **Client (UID) features** | Group by card + address, measure count, average amount and amount ratio | In this dataset the *same client keeps coming back*, and "different from their normal" is the strongest fraud clue. Ablation proof is in [Detailed results](#-detailed-results) |
| **Leave-one-out counts** | Training rows do not count themselves | Otherwise training rows would always show "count ≥ 1" while unseen rows show 0, a mismatch the model would exploit and then fail on |
| **Frequency counts** | "How common is this card / address / e-mail / browser / device?" | Rare combinations are often riskier, and counts work for thousands of categories without exploding the feature count |
| **E-mail, browser, OS, device parsing** | Split `chrome 63.0 for android` into family, strip version numbers | Version numbers are noise; the family (Chrome on Android) is the useful part |
| **Hour and day-of-week** | Extracted from the time column | Fraud has daily rhythms |
| **Dropped KMeans clustering** | Removed after testing | It added just +0.001 PR-AUC, which is not worth the complexity |
| **Feature selection (top 200)** | Keep the 200 most useful of 461, holding **97.2%** of total gain | Faster tuning and scoring with almost no information lost |

### Models

| Decision | What I chose | Why |
|---|---|---|
| **Gradient-boosted trees** (LightGBM, XGBoost, CatBoost) | The three leading libraries for table-style data | This data is a big spreadsheet with missing values, categories and non-linear patterns, which is the sweet spot for boosted trees. The results confirm it: **Logistic Regression PR-AUC 0.17 → Random Forest 0.50 → LightGBM 0.56** |
| **Why three different boosters** | LightGBM, XGBoost and CatBoost | They grow trees differently and make *different mistakes*, so blending them can help. CatBoost also handles text categories natively |
| **Baselines first** | Logistic Regression and Random Forest on the same 32 features | You cannot claim a complex model is good until you know what a simple one scores |
| **Optuna on PR-AUC** | Automatic smart search for settings, scored on validation PR-AUC | Tuning on the metric that matters for rare events, rather than guessing parameters by hand |
| **Fast search, slow final fit** | Search with learning rate 0.08 on **half** the rows, then refit with **0.03** on **all** rows | Earlier runs took over 100 minutes per model for little gain. A fast search finds good settings quickly; a slow final fit squeezes out accuracy |
| **Rank-normalised ensemble** | Convert each model's score to a 0–1 rank (using the validation score distribution), then take a weighted average | The three models speak different "score languages". Ranks put them on one scale, and a *single* transaction can still be scored (no batch needed) |
| **Blend weights chosen on validation** | Grid search over weights | Honest: weights are not tuned on test |
| **What the search chose** | **LightGBM 100%, XGBoost 0%, CatBoost 0%** | I report this openly. On validation, LightGBM alone was best, so the "Ensemble" scores exactly like LightGBM. The other two stay in the bundle for comparison. The app shows a note about this |
| **Two thresholds** | *Max-F1* (balanced) and *recall ≥ 80%* (aggressive) | Different businesses want different trade-offs. The slider on the Model performance page shows the full curve |

### Product and engineering

| Decision | What I chose | Why |
|---|---|---|
| **A separate compact model for the live form** | LightGBM trained on only the **32 fields a person can type** | A model trained on 461 columns cannot be fed 461 values by hand. The compact model keeps the form honest and consistent with training (test PR-AUC **0.503**). The full models live on the *Batch scoring* page |
| **One shared module** (`fraud_features.py`) | Notebook, app and the future API all import it | Prevents *train/serve drift*, where the training code and the live code calculate features differently |
| **One bundle file** | A single `fraud_bundle.joblib` with builder, models, thresholds and metrics | Easy to deploy: the app just loads one file. A round-trip test proves reloaded scores equal the originals |
| **Pinned library versions** | Exact versions in `requirements.txt` | Saved models only reload safely with the same library versions |
| **"What drove this score" chart** | Per-feature contributions from LightGBM | A risk score without a reason is hard to trust. Reviewers need to see *why* |

---

## 📊 Detailed results

All numbers are on the **untouched test set** (88,581 transactions, 3,083 fraud), with each threshold chosen on validation.

### Every model, balanced threshold (max-F1)

| Model | ROC-AUC | PR-AUC | F1 | Precision | Recall | Fraud caught | False alarms |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **LightGBM** ⭐ | **0.913** | **0.562** | **0.537** | 0.562 | 0.514 | 1,585 | 1,234 |
| **Ensemble** (= LightGBM) | 0.913 | 0.562 | 0.537 | 0.562 | 0.514 | 1,585 | 1,234 |
| XGBoost | 0.907 | 0.537 | 0.507 | 0.515 | 0.500 | 1,541 | 1,454 |
| CatBoost | 0.901 | 0.529 | 0.512 | 0.587 | 0.454 | 1,401 | 985 |
| LightGBM (compact, 32 fields) | 0.902 | 0.503 | 0.506 | 0.585 | 0.446 | 1,374 | 976 |
| Random Forest (baseline) | 0.891 | 0.498 | 0.510 | 0.506 | 0.514 | 1,586 | 1,550 |
| Logistic Regression (baseline) | 0.786 | 0.173 | 0.242 | 0.250 | 0.234 | 722 | 2,166 |

### Every model, high-recall threshold (recall target ≥ 80%)

| Model | Precision | Recall | Fraud caught | False alarms |
|---|:---:|:---:|:---:|:---:|
| LightGBM / Ensemble | 0.225 | 0.764 | 2,356 | 8,097 |
| XGBoost | 0.199 | 0.776 | 2,392 | 9,636 |
| CatBoost | 0.188 | 0.768 | 2,367 | 10,250 |
| LightGBM (compact) | 0.176 | 0.775 | 2,390 | 11,217 |

> The threshold was set to reach 80% recall on *validation*. On the later *test* period it reaches about **76–78%**. That small gap is exactly what honest, forward-in-time evaluation looks like, because fraud patterns drift.

### Do the extra features really help? (ablation)

Same LightGBM settings, three feature sets:

| Feature set | # features | Validation PR-AUC | Test PR-AUC | Test ROC-AUC |
|---|:---:|:---:|:---:|:---:|
| A. Compact | 32 | 0.572 | 0.503 | 0.899 |
| B. All features, no client features | 455 | 0.623 | 0.546 | 0.904 |
| C. All features **+ client (UID)** | 461 | **0.637** | **0.548** | **0.908** |

Reading it: using **all** columns is the big win (+0.04 PR-AUC over compact). Client features add a clear gain on validation (+0.015) and a smaller, consistent gain on test (+0.002). The rule "keep client features only if they help on validation" kept them.

### If a team can only review a limited number of alerts

Using the Ensemble, ranked by risk score:

| Alerts raised | Share of all transactions | Fraud among alerts (precision) | Fraud caught (recall) |
|---:|:---:|:---:|:---:|
| 522 | 0.6% | **93.7%** | 15.9% |
| 925 | 1.0% | **88.2%** | 26.5% |
| 1,959 | 2.2% | 70.3% | 44.7% |
| 3,120 | 3.5% | 52.6% | 53.3% |
| 5,290 | 6.0% | 37.3% | 64.0% |
| 10,419 | 11.8% | 22.6% | 76.4% |

**Takeaway:** the top of the list is extremely reliable (about 9 in 10 alerts are real fraud), and the model degrades gracefully as you widen the net. That is exactly what a small review team needs.

### What changed from v2 to v3

| | v2 | **v3 (this version)** |
|---|:---:|:---:|
| ROC-AUC | 0.90 | **0.913** |
| PR-AUC | 0.51 | **0.562** |
| F1 | 0.51 | **0.537** |
| Recall | 0.46 | **0.514** |
| Columns used by the main models | 27 of 434 | **all 434 (200 after selection)** |
| Client history features | none | **6 UID features** |
| Boosters | 2 | **3 + ensemble** |

Earlier versions are kept in the repo as `Fraud-Detection-v1.ipynb` and `Fraud-Detection-V2.ipynb`.

### Which signals matter most?

The model leans heavily on Vesta's anonymised **V**, **C** and **D** columns, plus the **client-history** and **frequency** features built in this project (for example `uid2_amt_mean`, `uid2_cnt`, `uid1_amt_mean`, `card1_freq`, `addr1_freq`), along with card, address and browser fields. See the *Top features* chart on the app's Model performance page for the exact ranking.

---

## 🧩 How the code is organised

```mermaid
classDiagram
    class FeatureBuilder {
        +fit(df)
        +transform(df)
        +fit_transform(df)
        cat_levels_
        freq_counts_
        uid_stats_
        feature_names_
        compact_names_
    }
    class GBDTScorer {
        model
        features
        kind : lgbm, xgb or cat
        +predict(X)
    }
    class RankNormalizer {
        +fit(scores)
        +transform(scores)
    }
    class EnsembleScorer {
        members
        normalizers
        weights
        +predict(X)
    }
    class fraud_features_helpers {
        +load_raw()
        +score_dataframe()
        +batch_score()
        +risk_level()
    }
    FeatureBuilder --> GBDTScorer : features for
    GBDTScorer --o EnsembleScorer : members
    RankNormalizer --o EnsembleScorer : one per member
    fraud_features_helpers ..> FeatureBuilder : uses
    fraud_features_helpers ..> EnsembleScorer : uses
```

| Piece | Job |
|---|---|
| `FeatureBuilder` | Learns from training data (category lists, counts, client stats), then turns *any* raw table into model-ready features. Missing columns are treated as unknown, so a form or API can send partial data |
| `GBDTScorer` | Wraps a trained LightGBM, XGBoost or CatBoost model together with the exact feature columns it expects |
| `RankNormalizer` | Converts a raw model score into a 0–1 rank using the validation score distribution |
| `EnsembleScorer` | Weighted average of the normalised member scores |
| `batch_score()` | Scores an uploaded CSV, with row-limit and column checks |

---

## 📁 Repository layout

```text
MultiModel-Fraud-Detection-System/
├── app.py                      # Streamlit app (6 pages)
├── fraud_features.py           # Shared feature engineering and scoring code
├── Fraud-Detection.ipynb       # Current training notebook (v3): train, tune, evaluate, save
├── Fraud-Detection-V2.ipynb    # Earlier iteration (kept for history)
├── Fraud-Detection-v1.ipynb    # First iteration (kept for history)
├── artifacts/
│   └── fraud_bundle.joblib     # Trained models, thresholds, metrics (about 36 MB)
├── transaction.csv             # Raw Kaggle data, stored with Git LFS
├── identity.csv                # Raw Kaggle identity data
├── requirements.txt            # Pinned versions to run the app
├── requirements-train.txt      # Extra packages to re-run the notebook
└── config.toml                 # Streamlit theme and upload limit
```

---

## 🚀 Run it yourself

### Option 1: just use the app (no install)
👉 **https://multimodel-fraud-detection-system.streamlit.app/**

### Option 2: run the app locally

```bash
git clone https://github.com/Anamijames/MultiModel-Fraud-Detection-System.git
cd MultiModel-Fraud-Detection-System

python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt

streamlit run app.py
```

The trained model is already in `artifacts/`, so the app works straight away.

### Option 3: retrain from scratch

1. Download the data from [Kaggle's IEEE-CIS competition](https://www.kaggle.com/c/ieee-fraud-detection/data) and place `transaction.csv` and `identity.csv` in the project folder. If `transaction.csv` is a tiny text file starting with `version https://git-lfs...`, run `git lfs pull` or use the Kaggle download.
2. Install the training extras and run the notebook:

```bash
pip install -r requirements-train.txt
jupyter notebook Fraud-Detection.ipynb      # then "Run All"
```

**Quick dry run** (about 15 minutes, to check everything works before the full run):

```bash
SAMPLE_ROWS=150000 N_TRIALS_LGBM=3 N_TRIALS_XGB=3 USE_CATBOOST=0 jupyter notebook Fraud-Detection.ipynb
# Windows PowerShell: $env:SAMPLE_ROWS=150000; $env:N_TRIALS_LGBM=3; $env:N_TRIALS_XGB=3; $env:USE_CATBOOST=0
```

<details>
<summary><b>⚙️ All settings (environment variables)</b></summary>

| Variable | Default | Meaning |
|---|:---:|---|
| `DATA_DIR` | `.` | Folder containing the CSV files |
| `ARTIFACT_DIR` | `artifacts` | Where the bundle is saved |
| `SAMPLE_ROWS` | all | Use only the first N rows (fast test runs) |
| `N_TRIALS_LGBM` | 12 | Optuna trials for LightGBM |
| `N_TRIALS_XGB` | 8 | Optuna trials for XGBoost |
| `TUNE_FRAC` | 0.5 | Share of training rows used while tuning |
| `TOP_K` | 200 | Features kept after importance-based selection |
| `USE_CATBOOST` | 1 | Set to 0 to skip CatBoost |
| `CATBOOST_ITERS` | 2000 | Maximum CatBoost trees |

</details>

> 🧷 **Keep versions pinned.** Saved models only reload correctly with the same library versions the notebook used (see `requirements.txt`). After changing `fraud_features.py`, retrain with *Run All* so the app and the bundle stay in sync.

---

## ⚠️ Limitations (honest ones)

I would rather be upfront about what this project is *not*:

- **It is a demo, not a production risk engine.** It has not been tested against live traffic, adversarial fraudsters or regulatory requirements.
- **Scores rank risk, they are not probabilities.** A score of 0.7 does not mean "70% chance of fraud". (The batch page adds an optional calibrated column for the Ensemble.)
- **Recall is about 51% at the balanced setting.** Roughly half of fraud is still missed there. The high-recall setting catches about 76% but flags about 1 in 10 real customers.
- **One time-based split.** Results could shift on a different period, and fraud patterns change over time.
- **Anonymised features.** Vesta hides what many columns mean, so form labels like `card1` or `C1` are approximate and the model's reasoning cannot be fully translated into business language.
- **The live form sees only 32 fields.** It cannot use the hundreds of `V` columns or client history, so it is weaker (PR-AUC 0.503 vs 0.562). Use *Batch scoring* for the strongest results.
- **The "Ensemble" is currently just LightGBM,** because validation gave the other models zero weight.
- **Client features lean on card + address.** That is a proxy for a customer, not a real customer ID.

---

## 🛣️ Roadmap

- [ ] 🐳 **Docker** image for reproducible deployment
- [ ] ⚡ **FastAPI** service for real-time and bulk scoring (it will reuse `fraud_features.py` and the same bundle)

---

## 📚 Glossary for non-coders

| Term | Simple meaning |
|---|---|
| **Fraud** | A payment made by someone who is not the real card owner |
| **Model** | A program that learns patterns from past examples and then makes predictions on new ones |
| **Feature** | One clue given to the model (for example "hour of day" or "amount") |
| **Training / validation / test** | Study material / practice exam / final exam. The model must never see the final exam beforehand |
| **Data leakage** | Accidentally letting the model peek at answers or at the future, so its score looks better than reality |
| **Threshold** | The score above which a payment gets flagged. Lower it and you catch more fraud but also annoy more real customers |
| **Precision** | When the alarm rings, how often is it real fraud? |
| **Recall** | Of all the real fraud, how much did we catch? |
| **F1** | One number that balances precision and recall |
| **ROC-AUC / PR-AUC** | Scores from 0 to 1 for how well the model *ranks* risky payments above safe ones. PR-AUC is the stricter one for rare events |
| **Gradient boosting** | Building many small decision trees, each fixing the previous ones' mistakes |
| **Ensemble** | Combining several models, like asking several experts and weighing their opinions |
| **Optuna** | A tool that automatically tries many model settings and keeps the best |
| **Class weights** | Telling the model "a missed fraud costs more than a false alarm" |
| **SMOTE** | A technique that invents fake minority examples. Not used here |
| **Leave-one-out** | When counting, ignoring the row itself so it cannot "know" its own answer |
| **Ablation** | Removing a piece to prove it really helps |
| **Bundle** | The single saved file holding all trained models and settings |

---

## 👤 Author

**Anami James A**: B.E. Computer Science & Engineering, Yenepoya Institute of Technology (VTU). AI/ML engineer.

[![GitHub](https://img.shields.io/badge/GitHub-Anamijames-181717?style=flat&logo=github)](https://github.com/Anamijames)
[![LinkedIn](https://img.shields.io/badge/LinkedIn-Anami_James_A-0A66C2?style=flat&logo=linkedin)](https://www.linkedin.com/in/anami-james-a-9bb092333/)

**Data:** [IEEE-CIS Fraud Detection](https://www.kaggle.com/c/ieee-fraud-detection), Kaggle / Vesta Corporation. Please follow the competition's terms for data use.
## License
Code is released under the [MIT License](LICENSE).

<div align="center">

⭐ If this project helped you understand fraud detection, consider giving it a star.

</div>
