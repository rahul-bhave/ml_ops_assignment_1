"""Request / response contracts for the prediction API."""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class PatientFeatures(BaseModel):
    """One patient, using the 13 UCI Cleveland attributes."""

    model_config = ConfigDict(
        extra="forbid",
        json_schema_extra={
            "example": {
                "age": 63, "sex": 1, "cp": 4, "trestbps": 145, "chol": 233, "fbs": 1,
                "restecg": 2, "thalach": 150, "exang": 0, "oldpeak": 2.3, "slope": 3,
                "ca": 0, "thal": 6,
            }
        },
    )

    age: float = Field(ge=1, le=120, description="Age in years")
    sex: Literal[0, 1] = Field(description="1 = male, 0 = female")
    cp: Literal[1, 2, 3, 4] = Field(description="Chest pain type (1-4)")
    trestbps: float = Field(ge=50, le=260, description="Resting blood pressure, mm Hg")
    chol: float = Field(ge=80, le=700, description="Serum cholesterol, mg/dl")
    fbs: Literal[0, 1] = Field(description="Fasting blood sugar > 120 mg/dl")
    restecg: Literal[0, 1, 2] = Field(description="Resting ECG result")
    thalach: float = Field(ge=40, le=250, description="Maximum heart rate achieved")
    exang: Literal[0, 1] = Field(description="Exercise-induced angina")
    oldpeak: float = Field(ge=0, le=10, description="ST depression induced by exercise")
    slope: Literal[1, 2, 3] = Field(description="Slope of the peak exercise ST segment")
    # ca and thal are the two columns with missing values in the source data;
    # the pipeline imputes them, so the API accepts null for both.
    ca: Literal[0, 1, 2, 3] | None = Field(default=None, description="Major vessels coloured (0-3)")
    thal: Literal[3, 6, 7] | None = Field(default=None, description="Thallium test: 3, 6 or 7")


class PredictionResponse(BaseModel):
    prediction: int = Field(description="1 = heart disease likely, 0 = unlikely")
    label: str
    confidence: float = Field(description="Probability of the predicted class")
    probability_disease: float = Field(description="Model probability of heart disease")
    model_name: str
    model_version: str
    request_id: str
