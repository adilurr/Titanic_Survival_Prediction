"""Model loading and inference wrapper for Titanic survival prediction."""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any

import joblib
import pandas as pd

from app.schemas import PassengerInput, PredictionResponse

ROOT_DIR = Path(__file__).resolve().parent.parent
DEFAULT_MODEL_PATH = ROOT_DIR / "artifacts" / "model.joblib"
DEFAULT_METRICS_PATH = ROOT_DIR / "artifacts" / "metrics.json"


class TitanicModelService:
    """Loads the trained scikit-learn pipeline and serves predictions."""

    def __init__(
        self,
        model_path: Path | None = None,
        metrics_path: Path | None = None,
    ) -> None:
        resolved_model = Path(os.getenv("MODEL_PATH", str(model_path or DEFAULT_MODEL_PATH)))
        resolved_metrics = Path(
            os.getenv("METRICS_PATH", str(metrics_path or DEFAULT_METRICS_PATH))
        )

        if not resolved_model.exists():
            raise FileNotFoundError(
                f"Trained model artifact not found at {resolved_model}. Run `python train.py` first."
            )

        self.model_path = resolved_model
        self.pipeline = joblib.load(resolved_model)
        self.metrics: dict[str, Any] = {}
        if resolved_metrics.exists():
            self.metrics = json.loads(resolved_metrics.read_text(encoding="utf-8"))

    def predict(self, passenger: PassengerInput) -> PredictionResponse:
        """Predict survival probability and class for a single passenger."""
        frame = pd.DataFrame(
            [
                {
                    "Pclass": passenger.pclass,
                    "Sex": passenger.sex,
                    "Age": passenger.age,
                    "SibSp": passenger.sibsp,
                    "Parch": passenger.parch,
                    "Fare": passenger.fare,
                    "Embarked": passenger.embarked,
                }
            ]
        )

        start = time.perf_counter()
        probs = self.pipeline.predict_proba(frame)[0]
        inference_ms = round((time.perf_counter() - start) * 1000, 3)

        non_surv_prob = float(probs[0])
        surv_prob = float(probs[1])
        pred = 1 if surv_prob >= 0.5 else 0

        return PredictionResponse(
            survived=bool(pred),
            prediction=pred,
            label="Survived" if pred == 1 else "Did Not Survive",
            survival_probability=round(surv_prob, 4),
            non_survival_probability=round(non_surv_prob, 4),
            confidence=round(max(surv_prob, non_surv_prob), 4),
            inference_time_ms=inference_ms,
        )
