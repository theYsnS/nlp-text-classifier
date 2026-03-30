#!/usr/bin/env python3
"""Training script for the NLP text classification pipeline."""

from __future__ import annotations

import argparse
import json
import logging
import os
import random
import sys
from pathlib import Path

import mlflow
import numpy as np
import torch
import yaml
from dotenv import load_dotenv
from torch.utils.data import DataLoader
from transformers import AutoTokenizer

# Ensure project root is on sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data.dataset import TextClassificationDataset, load_dataframe, split_dataframe
from src.data.preprocessing import LabelEncoder
from src.models.classifier import TransformerClassifier
from src.training.trainer import Trainer, TrainerConfig

load_dotenv()
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(name)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger(__name__)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a Transformer text classifier.")
    parser.add_argument("--config", type=str, default="configs/default.yaml", help="Path to YAML config.")
    parser.add_argument("--model", type=str, default=None, help="Override model name.")
    parser.add_argument("--data", type=str, default=None, help="Override training data path.")
    parser.add_argument("--epochs", type=int, default=None, help="Override number of epochs.")
    parser.add_argument("--batch-size", type=int, default=None, help="Override batch size.")
    parser.add_argument("--lr", type=float, default=None, help="Override learning rate.")
    parser.add_argument("--seed", type=int, default=None, help="Override random seed.")
    parser.add_argument("--output-dir", type=str, default="models/best_model", help="Directory to export the final model.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    # Load config
    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    # Apply CLI overrides
    if args.model:
        cfg["model"]["name"] = args.model
    if args.data:
        cfg["data"]["train_path"] = args.data
    if args.epochs:
        cfg["training"]["epochs"] = args.epochs
    if args.batch_size:
        cfg["training"]["batch_size"] = args.batch_size
    if args.lr:
        cfg["training"]["learning_rate"] = args.lr
    if args.seed:
        cfg["training"]["seed"] = args.seed

    seed = cfg["training"]["seed"]
    set_seed(seed)

    # ---- Data -----------------------------------------------------------
    logger.info("Loading data from %s", cfg["data"]["train_path"])
    df = load_dataframe(cfg["data"]["train_path"])
    text_col = cfg["data"]["text_column"]
    label_col = cfg["data"]["label_column"]

    label_encoder = LabelEncoder().fit(df[label_col].astype(str).tolist())
    logger.info("Classes (%d): %s", label_encoder.num_classes, label_encoder.classes)
    cfg["model"]["num_labels"] = label_encoder.num_classes

    val_df = None
    if cfg["data"].get("val_path"):
        val_df = load_dataframe(cfg["data"]["val_path"])
        train_df = df
    else:
        train_df, val_df, _ = split_dataframe(
            df,
            val_ratio=cfg["data"]["val_split"],
            test_ratio=cfg["data"]["test_split"],
            seed=seed,
            stratify_col=label_col,
        )

    tokenizer = AutoTokenizer.from_pretrained(cfg["model"]["name"])
    max_length = cfg["data"]["max_length"]

    train_dataset = TextClassificationDataset(
        texts=train_df[text_col].tolist(),
        labels=label_encoder.transform(train_df[label_col].astype(str).tolist()).tolist(),
        tokenizer=tokenizer,
        max_length=max_length,
        augment=True,
    )
    val_dataset = TextClassificationDataset(
        texts=val_df[text_col].tolist(),
        labels=label_encoder.transform(val_df[label_col].astype(str).tolist()).tolist(),
        tokenizer=tokenizer,
        max_length=max_length,
        augment=False,
    )

    train_loader = DataLoader(
        train_dataset, batch_size=cfg["training"]["batch_size"], shuffle=True, num_workers=0
    )
    val_loader = DataLoader(
        val_dataset, batch_size=cfg["training"]["batch_size"], shuffle=False, num_workers=0
    )

    # ---- Model ----------------------------------------------------------
    model = TransformerClassifier(
        model_name=cfg["model"]["name"],
        num_labels=cfg["model"]["num_labels"],
        dropout=cfg["model"]["dropout"],
        classifier_hidden_dim=cfg["model"].get("classifier_hidden_dim"),
        freeze_base=cfg["model"].get("freeze_base", False),
        freeze_n_layers=cfg["model"].get("freeze_n_layers", 0),
    )

    # ---- Training -------------------------------------------------------
    trainer_config = TrainerConfig(
        epochs=cfg["training"]["epochs"],
        learning_rate=cfg["training"]["learning_rate"],
        weight_decay=cfg["training"]["weight_decay"],
        warmup_ratio=cfg["training"]["warmup_ratio"],
        lr_scheduler=cfg["training"]["lr_scheduler"],
        max_grad_norm=cfg["training"]["max_grad_norm"],
        gradient_accumulation_steps=cfg["training"]["gradient_accumulation_steps"],
        fp16=cfg["training"]["fp16"],
        early_stopping_patience=cfg["training"]["early_stopping_patience"],
        early_stopping_metric=cfg["training"]["early_stopping_metric"],
        log_every_n_steps=cfg["mlflow"]["log_every_n_steps"],
        checkpoint_dir=cfg["checkpoint"]["save_dir"],
        save_best_only=cfg["checkpoint"]["save_best_only"],
        monitor_metric=cfg["checkpoint"]["monitor"],
        monitor_mode=cfg["checkpoint"]["mode"],
        seed=seed,
    )

    mlflow.set_tracking_uri(cfg["mlflow"]["tracking_uri"])
    mlflow.set_experiment(cfg["mlflow"]["experiment_name"])

    with mlflow.start_run(run_name=cfg["mlflow"].get("run_name")):
        mlflow.log_params(
            {
                "model_name": cfg["model"]["name"],
                "num_labels": cfg["model"]["num_labels"],
                "max_length": max_length,
                "batch_size": cfg["training"]["batch_size"],
                "learning_rate": cfg["training"]["learning_rate"],
                "epochs": cfg["training"]["epochs"],
                "weight_decay": cfg["training"]["weight_decay"],
                "lr_scheduler": cfg["training"]["lr_scheduler"],
                "fp16": cfg["training"]["fp16"],
                "train_samples": len(train_dataset),
                "val_samples": len(val_dataset),
            }
        )

        trainer = Trainer(
            model=model,
            train_loader=train_loader,
            val_loader=val_loader,
            config=trainer_config,
            label_names=label_encoder.classes,
        )
        trainer.train()

    # ---- Export ----------------------------------------------------------
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Copy best checkpoint
    best_ckpt = Path(trainer_config.checkpoint_dir) / "best_model.pt"
    if best_ckpt.exists():
        import shutil
        shutil.copy(best_ckpt, output_dir / "best_model.pt")

    # Save config for serving
    export_cfg = {
        "model": {
            "name": cfg["model"]["name"],
            "num_labels": cfg["model"]["num_labels"],
            "dropout": cfg["model"]["dropout"],
            "classifier_hidden_dim": cfg["model"].get("classifier_hidden_dim"),
            "max_length": max_length,
        },
        "labels": label_encoder.classes,
    }
    with open(output_dir / "config.yaml", "w") as f:
        yaml.safe_dump(export_cfg, f)

    logger.info("Model exported to %s", output_dir)


if __name__ == "__main__":
    main()
