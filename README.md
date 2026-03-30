# NLP Text Classifier

[![CI](https://github.com/theYsnS/nlp-text-classifier/actions/workflows/ci.yml/badge.svg)](https://github.com/theYsnS/nlp-text-classifier/actions/workflows/ci.yml)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Code style: ruff](https://img.shields.io/badge/code%20style-ruff-000000.svg)](https://github.com/astral-sh/ruff)

An end-to-end NLP text classification pipeline built with HuggingFace Transformers, MLflow experiment tracking, and a FastAPI serving layer.

## Architecture

```
                              NLP Text Classification Pipeline
 ──────────────────────────────────────────────────────────────────────────────

  ┌──────────┐    ┌────────────────┐    ┌────────────────┐    ┌────────────┐
  │  Raw Data│───>│ Preprocessing  │───>│   Training     │───>│ Evaluation │
  │ CSV/JSON │    │ Clean + Encode │    │ Fine-tune LM   │    │ Metrics    │
  └──────────┘    └────────────────┘    └───────┬────────┘    └─────┬──────┘
                                                │                   │
                                        ┌───────▼────────┐         │
                                        │    MLflow       │◄────────┘
                                        │ Experiment      │
                                        │ Tracking        │
                                        └───────┬────────┘
                                                │
                                        ┌───────▼────────┐
                                        │  FastAPI        │
                                        │  Serving API    │
                                        │  /predict       │
                                        └────────────────┘
```

## Features

- **Multi-model support** -- BERT, DistilBERT, RoBERTa, DeBERTa, ALBERT, ELECTRA via a single config flag
- **Custom classification head** -- two-layer MLP with GELU activation and configurable hidden dimension
- **Layer freezing** -- freeze the full backbone or the first N encoder layers for transfer learning
- **Mixed-precision training** -- automatic FP16 with `torch.cuda.amp` for faster iteration on GPU
- **Learning-rate scheduling** -- linear warmup followed by cosine, linear, or constant decay
- **Gradient accumulation** -- simulate larger batch sizes on limited hardware
- **Early stopping** -- patience-based stopping on any validation metric
- **MLflow integration** -- log hyperparameters, per-epoch metrics, and best checkpoints automatically
- **Data augmentation** -- synonym replacement, random deletion, random swap, and a back-translation placeholder
- **FastAPI serving** -- single and batch prediction endpoints with Pydantic validation
- **Docker multi-stage build** -- separate `trainer` and `serving` targets
- **CI pipeline** -- GitHub Actions with ruff linting and pytest

## Quick Start

```bash
# Clone
git clone https://github.com/theYsnS/nlp-text-classifier.git
cd nlp-text-classifier

# Create virtual environment
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

## Training

Prepare a CSV or JSON file with at least a `text` and a `label` column, then run:

```bash
python scripts/train.py --config configs/default.yaml \
                         --data data/train.csv \
                         --epochs 5 \
                         --batch-size 32 \
                         --lr 2e-5
```

Override the backbone model on the fly:

```bash
python scripts/train.py --model roberta-base --epochs 3
```

Monitor experiments in the MLflow UI:

```bash
mlflow ui --backend-store-uri mlruns
```

## Evaluation

```bash
python scripts/evaluate.py --model-dir models/best_model \
                           --test-data data/test.csv
```

## API

Start the inference server:

```bash
uvicorn src.serving.api:app --reload
```

### Endpoints

| Method | Path             | Description              |
|--------|------------------|--------------------------|
| POST   | `/predict`       | Classify a single text   |
| POST   | `/predict/batch` | Classify multiple texts  |
| GET    | `/model/info`    | Model metadata           |

**Example request:**

```bash
curl -X POST http://localhost:8000/predict \
     -H "Content-Type: application/json" \
     -d '{"text": "This product is fantastic!"}'
```

**Example response:**

```json
{
  "label": "positive",
  "confidence": 0.9732,
  "probabilities": {
    "negative": 0.0105,
    "neutral": 0.0163,
    "positive": 0.9732
  }
}
```

Interactive docs are available at `http://localhost:8000/docs`.

## Docker

```bash
# Training
docker build --target trainer -t nlp-classifier-train .
docker run --gpus all -v $(pwd)/data:/app/data nlp-classifier-train --config configs/default.yaml

# Serving
docker build --target serving -t nlp-classifier-serve .
docker run -p 8000:8000 -v $(pwd)/models:/app/models nlp-classifier-serve
```

## Results (Example)

Evaluated on AG News (4-class topic classification, 7 600 test samples):

| Model             | Accuracy | F1 (weighted) | F1 (macro) |
|-------------------|----------|---------------|------------|
| DistilBERT-base   | 0.9412   | 0.9410        | 0.9408     |
| BERT-base         | 0.9485   | 0.9483        | 0.9481     |
| RoBERTa-base      | 0.9531   | 0.9530        | 0.9527     |

## Project Structure

```
nlp-text-classifier/
├── configs/default.yaml        # Training configuration
├── scripts/
│   ├── train.py                # Training entry point
│   └── evaluate.py             # Evaluation entry point
├── src/
│   ├── data/
│   │   ├── dataset.py          # PyTorch Dataset + augmentation
│   │   └── preprocessing.py    # Text cleaning, tokenization, label encoding
│   ├── models/
│   │   └── classifier.py       # TransformerClassifier model
│   ├── training/
│   │   ├── trainer.py          # Training loop + MLflow + early stopping
│   │   └── metrics.py          # Classification metrics
│   └── serving/
│       ├── api.py              # FastAPI application
│       └── schemas.py          # Pydantic request/response models
├── tests/                      # pytest test suite
├── Dockerfile                  # Multi-stage Docker build
├── requirements.txt
├── pyproject.toml              # Project metadata + ruff config
└── .github/workflows/ci.yml   # CI pipeline
```

## License

[MIT](LICENSE)
