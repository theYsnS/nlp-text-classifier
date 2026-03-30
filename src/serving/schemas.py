"""Pydantic schemas for the serving API."""

from __future__ import annotations

from pydantic import BaseModel, Field


class PredictionRequest(BaseModel):
    text: str = Field(..., min_length=1, description="Input text to classify.")

    model_config = {"json_schema_extra": {"examples": [{"text": "This movie was absolutely great!"}]}}


class BatchPredictionRequest(BaseModel):
    texts: list[str] = Field(..., min_length=1, description="List of texts to classify.")


class PredictionResponse(BaseModel):
    label: str = Field(..., description="Predicted class label.")
    confidence: float = Field(..., ge=0.0, le=1.0, description="Prediction confidence.")
    probabilities: dict[str, float] = Field(
        ..., description="Per-class probability distribution."
    )


class BatchPredictionResponse(BaseModel):
    predictions: list[PredictionResponse]


class ModelInfoResponse(BaseModel):
    model_name: str
    num_labels: int
    labels: list[str]
    max_length: int
    device: str
