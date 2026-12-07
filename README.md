# Titanic Survival Prediction

A deployable machine learning web service and interactive UI that predicts Titanic passenger survival using a scikit-learn `LogisticRegression` pipeline served with FastAPI.

## Project Structure

```text
Titanic_Survival_Prediction/
├── app/
│   ├── main.py              # FastAPI endpoints (/, /health, /model-info, /predict)
│   ├── model.py             # Artifact loader and prediction service
│   ├── schemas.py           # Pydantic validation (supports strings & legacy 0/1/2 encodings)
│   └── static/index.html    # Responsive web UI
├── artifacts/
│   ├── model.joblib         # Trained preprocessing + LogisticRegression pipeline
│   └── metrics.json         # Evaluation metrics from train.py
├── data/
│   └── titanic.csv          # 891-row Titanic dataset
├── tests/
│   └── test_app.py          # Pytest suite for API, validation, and training
├── .github/workflows/ci.yml # GitHub Actions CI (train + pytest)
├── Dockerfile               # Production container (respects $PORT, defaults to 8000)
├── docker-compose.yml       # Local container startup
├── requirements.txt         # Runtime and test dependencies
├── train.py                 # Reproducible training & evaluation script
└── Titanic_Survival_Prediction.ipynb
```

## Quick Start (Local)

```bash
python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
# Linux/macOS:
# source .venv/bin/activate

pip install -r requirements.txt
python train.py
uvicorn app.main:app --reload --port 8000
```

- **Web UI:** `http://localhost:8000/`
- **Swagger API Docs:** `http://localhost:8000/docs`
- **Health Check:** `http://localhost:8000/health`

## Run Tests

```bash
python -m pytest -v
```

## Docker Deployment

```bash
docker compose up --build
```

Or build and run directly (compatible with Railway, Render, Fly.io, and Cloud Run via `$PORT`):

```bash
docker build -t titanic-survival-api .
docker run -p 8000:8000 -e PORT=8000 titanic-survival-api
```

## API Usage (`POST /predict`)

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "pclass": 1,
    "sex": "female",
    "age": 35,
    "sibsp": 1,
    "parch": 0,
    "fare": 53.10,
    "embarked": "S"
  }'
```
