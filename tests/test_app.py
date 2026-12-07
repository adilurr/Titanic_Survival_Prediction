"""API and training pipeline tests for Titanic Survival Prediction."""

from pathlib import Path

from fastapi.testclient import TestClient

from app.main import create_app
from train import train_and_evaluate


def test_health_and_ui() -> None:
    """GET /health and GET / should return HTTP 200 with model loaded."""
    app = create_app()
    with TestClient(app) as client:
        health = client.get("/health")
        ui = client.get("/")

    assert health.status_code == 200
    assert health.json() == {"status": "ok", "model_loaded": True}
    assert ui.status_code == 200
    assert "Titanic Survival Prediction" in ui.text


def test_model_info_returns_metrics() -> None:
    """GET /model-info should return saved evaluation metrics."""
    app = create_app()
    with TestClient(app) as client:
        res = client.get("/model-info")

    assert res.status_code == 200
    body = res.json()
    assert body["service"] == "titanic-survival-prediction"
    assert body["metrics"]["model"] == "LogisticRegression"
    assert 0.5 <= body["metrics"]["test_accuracy"] <= 1.0


def test_predict_high_and_low_survival_profiles() -> None:
    """POST /predict should predict survival for 1st-class female and non-survival for 3rd-class male."""
    app = create_app()
    with TestClient(app) as client:
        likely_survivor = client.post(
            "/predict",
            json={
                "pclass": 1,
                "sex": "female",
                "age": 35,
                "sibsp": 1,
                "parch": 0,
                "fare": 53.10,
                "embarked": "S",
            },
        )
        unlikely_survivor = client.post(
            "/predict",
            json={
                "pclass": 3,
                "sex": "male",
                "age": 22,
                "sibsp": 1,
                "parch": 0,
                "fare": 7.25,
                "embarked": "S",
            },
        )

    assert likely_survivor.status_code == 200
    s_body = likely_survivor.json()
    assert s_body["survived"] is True
    assert s_body["prediction"] == 1
    assert s_body["survival_probability"] > 0.5

    assert unlikely_survivor.status_code == 200
    u_body = unlikely_survivor.json()
    assert u_body["survived"] is False
    assert u_body["prediction"] == 0
    assert u_body["survival_probability"] < 0.5


def test_predict_legacy_numeric_encoding() -> None:
    """POST /predict should support legacy notebook encodings (sex=0/1, embarked=0/1/2)."""
    app = create_app()
    with TestClient(app) as client:
        res = client.post(
            "/predict",
            json={
                "pclass": 1,
                "sex": 1,
                "age": 29,
                "sibsp": 0,
                "parch": 0,
                "fare": 80.0,
                "embarked": 1,
            },
        )

    assert res.status_code == 200
    assert res.json()["survived"] is True


def test_predict_validation_errors() -> None:
    """POST /predict should reject invalid Pclass or negative age with HTTP 422."""
    app = create_app()
    with TestClient(app) as client:
        bad_pclass = client.post(
            "/predict",
            json={
                "pclass": 4,
                "sex": "male",
                "age": 30,
                "sibsp": 0,
                "parch": 0,
                "fare": 10.0,
                "embarked": "S",
            },
        )
        bad_age = client.post(
            "/predict",
            json={
                "pclass": 2,
                "sex": "female",
                "age": -5,
                "sibsp": 0,
                "parch": 0,
                "fare": 10.0,
                "embarked": "S",
            },
        )

    assert bad_pclass.status_code == 422
    assert bad_age.status_code == 422


def test_train_pipeline_reproducible(tmp_path: Path) -> None:
    """train_and_evaluate should produce model.joblib and metrics.json cleanly."""
    model_out = tmp_path / "model.joblib"
    metrics_out = tmp_path / "metrics.json"
    metrics = train_and_evaluate(model_path=model_out, metrics_path=metrics_out)

    assert model_out.exists()
    assert metrics_out.exists()
    assert metrics["dataset_rows"] == 891
    assert metrics["test_accuracy"] > 0.75
