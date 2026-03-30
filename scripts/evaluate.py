#!/usr/bin/env python3
"""Evaluation script: load a trained model and compute metrics on a test set."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import torch
import yaml
from torch.utils.data import DataLoader
from transformers import AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data.dataset import TextClassificationDataset, load_dataframe
from src.data.preprocessing import LabelEncoder
from src.models.classifier import TransformerClassifier
from src.training.metrics import compute_metrics

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(name)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate a trained text classifier.")
    parser.add_argument("--model-dir", type=str, required=True, help="Path to exported model directory.")
    parser.add_argument("--test-data", type=str, required=True, help="Path to test data (CSV/JSON).")
    parser.add_argument("--text-column", type=str, default="text")
    parser.add_argument("--label-column", type=str, default="label")
    parser.add_argument("--batch-size", type=int, default=64)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    model_dir = Path(args.model_dir)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Load config
    with open(model_dir / "config.yaml") as f:
        cfg = yaml.safe_load(f)

    # Label encoder
    label_encoder = LabelEncoder().fit(cfg["labels"])

    # Tokenizer & model
    tokenizer = AutoTokenizer.from_pretrained(cfg["model"]["name"])
    model = TransformerClassifier(
        model_name=cfg["model"]["name"],
        num_labels=cfg["model"]["num_labels"],
        dropout=cfg["model"].get("dropout", 0.3),
        classifier_hidden_dim=cfg["model"].get("classifier_hidden_dim"),
    )
    checkpoint = torch.load(model_dir / "best_model.pt", map_location=device, weights_only=True)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device).eval()

    # Test data
    df = load_dataframe(args.test_data)
    dataset = TextClassificationDataset(
        texts=df[args.text_column].tolist(),
        labels=label_encoder.transform(df[args.label_column].astype(str).tolist()).tolist(),
        tokenizer=tokenizer,
        max_length=cfg["model"].get("max_length", 256),
        augment=False,
    )
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False)

    # Inference
    all_preds: list[int] = []
    all_labels: list[int] = []

    with torch.no_grad():
        for batch in loader:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"]

            outputs = model(input_ids, attention_mask=attention_mask)
            preds = outputs["logits"].argmax(dim=-1).cpu().tolist()
            all_preds.extend(preds)
            all_labels.extend(labels.tolist())

    # Metrics
    metrics = compute_metrics(all_labels, all_preds, label_names=label_encoder.classes)
    print("\n" + "=" * 60)
    print("EVALUATION RESULTS")
    print("=" * 60)
    print(f"Samples:            {len(all_labels)}")
    print(f"Accuracy:           {metrics.accuracy:.4f}")
    print(f"F1 (weighted):      {metrics.f1_weighted:.4f}")
    print(f"F1 (macro):         {metrics.f1_macro:.4f}")
    print(f"Precision (wt.):    {metrics.precision_weighted:.4f}")
    print(f"Recall (wt.):       {metrics.recall_weighted:.4f}")
    print("=" * 60)
    print("\nClassification Report:\n")
    print(metrics.report)
    print("Confusion Matrix:\n")
    print(metrics.confusion_matrix)


if __name__ == "__main__":
    main()
