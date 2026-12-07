"""Pydantic request and response schemas for the Titanic Survival API."""

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator


class PassengerInput(BaseModel):
    """Input passenger attributes for survival prediction."""

    pclass: Literal[1, 2, 3] = Field(
        ..., description="Ticket class: 1 = 1st, 2 = 2nd, 3 = 3rd"
    )
    sex: Literal["male", "female"] = Field(
        ..., description="Passenger sex ('male'/'female' or legacy 0/1)"
    )
    age: float = Field(..., ge=0.0, le=120.0, description="Age in years")
    sibsp: int = Field(
        ..., ge=0, le=20, description="Number of siblings/spouses aboard"
    )
    parch: int = Field(
        ..., ge=0, le=20, description="Number of parents/children aboard"
    )
    fare: float = Field(..., ge=0.0, le=10000.0, description="Passenger fare in GBP")
    embarked: Literal["S", "C", "Q"] = Field(
        ...,
        description="Port of embarkation: S (Southampton), C (Cherbourg), Q (Queenstown)",
    )

    @field_validator("sex", mode="before")
    @classmethod
    def normalize_sex(cls, value: Any) -> Any:
        """Accept case-insensitive strings or legacy notebook integers (0=male, 1=female)."""
        if value in (0, "0"):
            return "male"
        if value in (1, "1"):
            return "female"
        if isinstance(value, str):
            return value.strip().lower()
        return value

    @field_validator("embarked", mode="before")
    @classmethod
    def normalize_embarked(cls, value: Any) -> Any:
        """Accept case-insensitive port codes or legacy notebook integers (0=S, 1=C, 2=Q)."""
        legacy_map = {0: "S", "0": "S", 1: "C", "1": "C", 2: "Q", "2": "Q"}
        if value in legacy_map:
            return legacy_map[value]
        if isinstance(value, str):
            return value.strip().upper()
        return value


class PredictionResponse(BaseModel):
    """Prediction output returned by POST /predict."""

    survived: bool
    prediction: int
    label: str
    survival_probability: float
    non_survival_probability: float
    confidence: float
    inference_time_ms: float


class HealthResponse(BaseModel):
    """Health check response returned by GET /health."""

    model_config = ConfigDict(protected_namespaces=())

    status: str
    model_loaded: bool
