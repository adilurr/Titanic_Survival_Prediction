# Titanic Survival Prediction

A deployable scikit-learn `LogisticRegression` pipeline and FastAPI web service with a 1912 passenger manifest UI for predicting Titanic survival.

[![CI & Release](https://github.com/adilurr/Titanic_Survival_Prediction/actions/workflows/ci.yml/badge.svg)](https://github.com/adilurr/Titanic_Survival_Prediction/actions/workflows/ci.yml)

- **Live Web UI:** https://titanic-api-production-cdc93e3a.up.railway.app
- **Swagger API Docs:** https://titanic-api-production-cdc93e3a.up.railway.app/docs
- **Health Check:** https://titanic-api-production-cdc93e3a.up.railway.app/health
- **Latest GitHub Release:** https://github.com/adilurr/Titanic_Survival_Prediction/releases/tag/v1.0.0

---

## Architecture

```mermaid
flowchart LR
    UI["1912 Manifest Web UI (GET /)"] -->|"POST /predict (JSON)"| API["FastAPI Service (app/main.py)"]
    API -->|"Pydantic validation"| PIPE["Sklearn Pipeline (Imputer + Scaler + OHE + LogisticRegression)"]
    PIPE -->|"Prediction + probabilities + ms"| UI
    TRAIN["train.py + data/titanic.csv"] -->|"Saves"| ART["artifacts/model.joblib & metrics.json"]
```

---

## Data & Model Metrics

- **Notebook (`Titanic_Survival_Prediction.ipynb`):** Loads `/content/train.csv` (`891` rows × `12` columns: `PassengerId`, `Survived`, `Pclass`, `Name`, `Sex`, `Age`, `SibSp`, `Parch`, `Ticket`, `Fare`, `Cabin`, `Embarked`). *TODO: Add the exact upstream Kaggle link — the data has the same `891`-row, `12`-column schema as Kaggle's Titanic `train.csv`.*
- **Deployable Service (`data/titanic.csv`):** Uses the `891`-row Titanic CSV (`549` non-survivors, `342` survivors) sourced from `https://raw.githubusercontent.com/datasciencedojo/datasets/master/titanic.csv`.
- **Notebook Requirements:** Notebook-only imports (`matplotlib`, `seaborn`, `flask`, `pyngrok`, etc.) are listed in [`requirements-notebook.txt`](requirements-notebook.txt); service dependencies are in [`requirements.txt`](requirements.txt).
- **Verified `train.py` Metrics (`712` train / `179` test split):**
  - `train_accuracy`: `0.8076` | `test_accuracy`: `0.8045`
  - `test_precision`: `0.7931` | `test_recall`: `0.6667` | `test_f1`: `0.7244` | `test_roc_auc`: `0.8437`
  - 5-fold stratified CV accuracy: `0.7935` (± `0.0172`)
  - *(Note: Earlier Colab notebook benchmark checks in [BENCHMARKS.md](BENCHMARKS.md) recorded the pre-refactor notebook as not reproducible because `/content/train.csv` was not in the repo then.)*

---

## Run Locally (Verified Commands)

```powershell
.\.venv\Scripts\python.exe train.py
.\.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```
- **Web UI:** `http://127.0.0.1:8000/`
- **Health Check:** `http://127.0.0.1:8000/health` (`{"status":"ok","model_loaded":true}`)
- **Model Info:** `http://127.0.0.1:8000/model-info`

### Docker / GHCR (Not Executed Locally)
`docker compose up --build` and `ghcr.io/adilurr/titanic_survival_prediction:1.0.0` are configured via `Dockerfile` / `docker-compose.yml`, **not executed on this host** because Docker is not installed.

---

## Tests

```powershell
.\.venv\Scripts\python.exe -m pytest -v
```
- **Verified result:** `6 passed, 7 warnings` (coverage is not configured).

---

## Screenshot

![Titanic Survival Prediction live UI](docs/screenshot.png)

---

## Limitations

- **Small dataset:** Trained and evaluated on only `891` passenger rows (`712` train / `179` test) in `data/titanic.csv`.
- **Single baseline model:** Uses one `LogisticRegression` pipeline on 7 tabular features (`Pclass`, `Sex`, `Age`, `SibSp`, `Parch`, `Fare`, `Embarked`), without non-linear feature engineering (e.g., title extraction from `Name` or cabin deck) or alternative model families.
- **No authentication or rate limiting:** Exposes public prediction endpoints without user auth or request throttling; `Titanic_Survival_Prediction.ipynb` also keeps `/content/train.csv` and `pyngrok` Colab cells while production serving uses `train.py` + `app/main.py`.
