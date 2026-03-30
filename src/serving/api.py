"""FastAPI application for model inference."""

from __future__ import annotations

import logging
import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import torch
import yaml
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from transformers import AutoTokenizer

from src.data.preprocessing import LabelEncoder, clean_text
from src.models.classifier import TransformerClassifier
from src.serving.schemas import (
    BatchPredictionRequest,
    BatchPredictionResponse,
    ModelInfoResponse,
    PredictionRequest,
    PredictionResponse,
)

load_dotenv()
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Global state filled at startup
# ---------------------------------------------------------------------------

_state: dict[str, Any] = {}


def _load_model() -> None:
    """Load model, tokenizer, and label encoder from the configured path."""
    model_path = Path(os.getenv("MODEL_PATH", "models/best_model"))
    config_path = model_path / "config.yaml"

    if not config_path.exists():
        raise FileNotFoundError(
            f"Model config not found at {config_path}. "
            "Export the model with scripts/train.py first."
        )

    with open(config_path) as f:
        cfg = yaml.safe_load(f)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    tokenizer = AutoTokenizer.from_pretrained(cfg["model"]["name"])
    model = TransformerClassifier(
        model_name=cfg["model"]["name"],
        num_labels=cfg["model"]["num_labels"],
        dropout=cfg["model"].get("dropout", 0.3),
        classifier_hidden_dim=cfg["model"].get("classifier_hidden_dim"),
    )

    checkpoint = torch.load(model_path / "best_model.pt", map_location=device, weights_only=True)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device).eval()

    label_encoder = LabelEncoder()
    label_encoder.fit(cfg["labels"])

    _state.update(
        {
            "model": model,
            "tokenizer": tokenizer,
            "label_encoder": label_encoder,
            "device": device,
            "max_length": cfg["model"].get("max_length", 256),
            "config": cfg,
        }
    )
    logger.info("Model loaded from %s on %s.", model_path, device)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load model on startup."""
    _load_model()
    yield
    _state.clear()


app = FastAPI(
    title="NLP Text Classifier API",
    version="1.0.0",
    description="Inference API for a HuggingFace Transformer-based text classifier.",
    lifespan=lifespan,
)


# ---------------------------------------------------------------------------
# Inference helpers
# ---------------------------------------------------------------------------


def _predict_single(text: str) -> PredictionResponse:
    model: TransformerClassifier = _state["model"]
    tokenizer = _state["tokenizer"]
    label_encoder: LabelEncoder = _state["label_encoder"]
    device: torch.device = _state["device"]
    max_length: int = _state["max_length"]

    cleaned = clean_text(text)
    encoding = tokenizer(
        cleaned,
        padding="max_length",
        truncation=True,
        max_length=max_length,
        return_tensors="pt",
    )
    input_ids = encoding["input_ids"].to(device)
    attention_mask = encoding["attention_mask"].to(device)

    with torch.no_grad():
        outputs = model(input_ids, attention_mask=attention_mask)

    probs = torch.softmax(outputs["logits"], dim=-1).squeeze(0).cpu()
    pred_idx = int(probs.argmax())
    label = label_encoder.inverse_transform([pred_idx])[0]
    probabilities = {
        label_encoder.inverse_transform([i])[0]: round(float(probs[i]), 4)
        for i in range(len(probs))
    }
    return PredictionResponse(
        label=str(label),
        confidence=round(float(probs[pred_idx]), 4),
        probabilities=probabilities,
    )


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------


@app.post("/predict", response_model=PredictionResponse)
async def predict(request: PredictionRequest) -> PredictionResponse:
    """Classify a single text."""
    try:
        return _predict_single(request.text)
    except Exception as exc:
        logger.exception("Prediction failed.")
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.post("/predict/batch", response_model=BatchPredictionResponse)
async def predict_batch(request: BatchPredictionRequest) -> BatchPredictionResponse:
    """Classify a batch of texts."""
    try:
        predictions = [_predict_single(text) for text in request.texts]
        return BatchPredictionResponse(predictions=predictions)
    except Exception as exc:
        logger.exception("Batch prediction failed.")
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.get("/model/info", response_model=ModelInfoResponse)
async def model_info() -> ModelInfoResponse:
    """Return metadata about the loaded model."""
    label_encoder: LabelEncoder = _state["label_encoder"]
    cfg = _state["config"]
    return ModelInfoResponse(
        model_name=cfg["model"]["name"],
        num_labels=cfg["model"]["num_labels"],
        labels=label_encoder.classes,
        max_length=_state["max_length"],
        device=str(_state["device"]),
    )
