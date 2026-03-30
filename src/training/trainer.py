"""Custom training loop with mixed-precision, MLflow logging, and early stopping."""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import mlflow
import numpy as np
import torch
from torch.cuda.amp import GradScaler, autocast
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR, LambdaLR, LinearLR
from torch.utils.data import DataLoader

from src.training.metrics import ClassificationMetrics, compute_metrics

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Configuration dataclass
# ---------------------------------------------------------------------------


@dataclass
class TrainerConfig:
    epochs: int = 10
    learning_rate: float = 2e-5
    weight_decay: float = 0.01
    warmup_ratio: float = 0.1
    lr_scheduler: str = "cosine"
    max_grad_norm: float = 1.0
    gradient_accumulation_steps: int = 1
    fp16: bool = True
    early_stopping_patience: int = 3
    early_stopping_metric: str = "val_f1_weighted"
    log_every_n_steps: int = 50
    checkpoint_dir: str = "checkpoints"
    save_best_only: bool = True
    monitor_metric: str = "val_f1_weighted"
    monitor_mode: str = "max"
    seed: int = 42


# ---------------------------------------------------------------------------
# Early stopping
# ---------------------------------------------------------------------------


class EarlyStopping:
    """Stops training when a monitored metric stops improving."""

    def __init__(self, patience: int = 3, mode: str = "max", min_delta: float = 1e-4) -> None:
        self.patience = patience
        self.mode = mode
        self.min_delta = min_delta
        self.counter = 0
        self.best: float | None = None
        self.should_stop = False

    def step(self, value: float) -> bool:
        if self.best is None:
            self.best = value
            return False

        improved = (
            (value > self.best + self.min_delta)
            if self.mode == "max"
            else (value < self.best - self.min_delta)
        )

        if improved:
            self.best = value
            self.counter = 0
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.should_stop = True
        return self.should_stop


# ---------------------------------------------------------------------------
# Learning-rate schedule builders
# ---------------------------------------------------------------------------


def _build_scheduler(
    optimizer: torch.optim.Optimizer,
    total_steps: int,
    warmup_steps: int,
    scheduler_type: str,
) -> torch.optim.lr_scheduler.LRScheduler:
    """Create a learning-rate scheduler with linear warmup."""

    def warmup_lambda(current_step: int) -> float:
        if current_step < warmup_steps:
            return current_step / max(1, warmup_steps)
        return 1.0

    warmup_scheduler = LambdaLR(optimizer, warmup_lambda)

    if scheduler_type == "cosine":
        return torch.optim.lr_scheduler.SequentialLR(
            optimizer,
            schedulers=[
                warmup_scheduler,
                CosineAnnealingLR(optimizer, T_max=total_steps - warmup_steps),
            ],
            milestones=[warmup_steps],
        )
    if scheduler_type == "linear":
        return torch.optim.lr_scheduler.SequentialLR(
            optimizer,
            schedulers=[
                warmup_scheduler,
                LinearLR(optimizer, start_factor=1.0, end_factor=0.0, total_iters=total_steps - warmup_steps),
            ],
            milestones=[warmup_steps],
        )
    # constant with warmup
    return warmup_scheduler


# ---------------------------------------------------------------------------
# Trainer
# ---------------------------------------------------------------------------


class Trainer:
    """End-to-end training loop with MLflow tracking.

    Parameters
    ----------
    model : torch.nn.Module
        The classifier model.
    train_loader : DataLoader
        Training data loader.
    val_loader : DataLoader
        Validation data loader.
    config : TrainerConfig
        Training hyper-parameters.
    label_names : list[str] | None
        Human-readable label names for metrics reporting.
    """

    def __init__(
        self,
        model: torch.nn.Module,
        train_loader: DataLoader,
        val_loader: DataLoader,
        config: TrainerConfig | None = None,
        label_names: list[str] | None = None,
    ) -> None:
        self.config = config or TrainerConfig()
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = model.to(self.device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.label_names = label_names

        # Optimizer
        no_decay = {"bias", "LayerNorm.weight", "layernorm.weight"}
        params = [
            {
                "params": [
                    p
                    for n, p in self.model.named_parameters()
                    if p.requires_grad and not any(nd in n for nd in no_decay)
                ],
                "weight_decay": self.config.weight_decay,
            },
            {
                "params": [
                    p
                    for n, p in self.model.named_parameters()
                    if p.requires_grad and any(nd in n for nd in no_decay)
                ],
                "weight_decay": 0.0,
            },
        ]
        self.optimizer = AdamW(params, lr=self.config.learning_rate)

        # Scheduler
        total_steps = (
            len(self.train_loader)
            // self.config.gradient_accumulation_steps
            * self.config.epochs
        )
        warmup_steps = int(total_steps * self.config.warmup_ratio)
        self.scheduler = _build_scheduler(
            self.optimizer, total_steps, warmup_steps, self.config.lr_scheduler
        )

        # Mixed precision
        self.use_amp = self.config.fp16 and self.device.type == "cuda"
        self.scaler = GradScaler(enabled=self.use_amp)

        # Early stopping
        self.early_stopping = EarlyStopping(
            patience=self.config.early_stopping_patience,
            mode=self.config.monitor_mode,
        )

        # Checkpoint directory
        self.ckpt_dir = Path(self.config.checkpoint_dir)
        self.ckpt_dir.mkdir(parents=True, exist_ok=True)

        self.global_step = 0
        self.best_metric: float | None = None

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def train(self) -> dict[str, Any]:
        """Run the full training loop and return the best validation metrics."""
        logger.info("Starting training on %s for %d epochs.", self.device, self.config.epochs)
        history: dict[str, list[float]] = {
            "train_loss": [],
            "val_loss": [],
            "val_accuracy": [],
            "val_f1_weighted": [],
        }

        for epoch in range(1, self.config.epochs + 1):
            t0 = time.time()
            train_loss = self._train_epoch(epoch)
            val_metrics, val_loss = self._validate()
            elapsed = time.time() - t0

            history["train_loss"].append(train_loss)
            history["val_loss"].append(val_loss)
            history["val_accuracy"].append(val_metrics.accuracy)
            history["val_f1_weighted"].append(val_metrics.f1_weighted)

            logger.info(
                "Epoch %d/%d | train_loss=%.4f | val_loss=%.4f | val_acc=%.4f | val_f1=%.4f | %.1fs",
                epoch,
                self.config.epochs,
                train_loss,
                val_loss,
                val_metrics.accuracy,
                val_metrics.f1_weighted,
                elapsed,
            )

            # MLflow logging
            mlflow.log_metrics(
                {
                    "train_loss": train_loss,
                    "val_loss": val_loss,
                    **val_metrics.to_flat_dict(),
                    "learning_rate": self.optimizer.param_groups[0]["lr"],
                },
                step=epoch,
            )

            # Checkpoint
            monitor_value = val_metrics.to_flat_dict().get(
                self.config.monitor_metric, val_metrics.f1_weighted
            )
            self._maybe_save_checkpoint(epoch, monitor_value)

            # Early stopping
            if self.early_stopping.step(monitor_value):
                logger.info("Early stopping triggered at epoch %d.", epoch)
                break

        logger.info("Training complete. Best %s: %.4f", self.config.monitor_metric, self.best_metric)
        return history

    # ------------------------------------------------------------------
    # Internal methods
    # ------------------------------------------------------------------

    def _train_epoch(self, epoch: int) -> float:
        self.model.train()
        total_loss = 0.0
        self.optimizer.zero_grad()

        for step, batch in enumerate(self.train_loader):
            input_ids = batch["input_ids"].to(self.device)
            attention_mask = batch["attention_mask"].to(self.device)
            labels = batch["labels"].to(self.device)

            with autocast(device_type=self.device.type, enabled=self.use_amp):
                outputs = self.model(input_ids, attention_mask=attention_mask, labels=labels)
                loss = outputs["loss"] / self.config.gradient_accumulation_steps

            self.scaler.scale(loss).backward()

            if (step + 1) % self.config.gradient_accumulation_steps == 0:
                self.scaler.unscale_(self.optimizer)
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.config.max_grad_norm)
                self.scaler.step(self.optimizer)
                self.scaler.update()
                self.scheduler.step()
                self.optimizer.zero_grad()
                self.global_step += 1

                if self.global_step % self.config.log_every_n_steps == 0:
                    mlflow.log_metric(
                        "train_step_loss",
                        loss.item() * self.config.gradient_accumulation_steps,
                        step=self.global_step,
                    )

            total_loss += loss.item() * self.config.gradient_accumulation_steps

        return total_loss / len(self.train_loader)

    @torch.no_grad()
    def _validate(self) -> tuple[ClassificationMetrics, float]:
        self.model.eval()
        total_loss = 0.0
        all_preds: list[int] = []
        all_labels: list[int] = []

        for batch in self.val_loader:
            input_ids = batch["input_ids"].to(self.device)
            attention_mask = batch["attention_mask"].to(self.device)
            labels = batch["labels"].to(self.device)

            with autocast(device_type=self.device.type, enabled=self.use_amp):
                outputs = self.model(input_ids, attention_mask=attention_mask, labels=labels)

            total_loss += outputs["loss"].item()
            preds = outputs["logits"].argmax(dim=-1).cpu().tolist()
            all_preds.extend(preds)
            all_labels.extend(labels.cpu().tolist())

        avg_loss = total_loss / len(self.val_loader)
        metrics = compute_metrics(all_labels, all_preds, label_names=self.label_names)
        return metrics, avg_loss

    def _maybe_save_checkpoint(self, epoch: int, metric_value: float) -> None:
        is_better = self.best_metric is None or (
            metric_value > self.best_metric
            if self.config.monitor_mode == "max"
            else metric_value < self.best_metric
        )

        if is_better:
            self.best_metric = metric_value
            path = self.ckpt_dir / "best_model.pt"
            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": self.model.state_dict(),
                    "optimizer_state_dict": self.optimizer.state_dict(),
                    "metric": metric_value,
                },
                path,
            )
            mlflow.log_artifact(str(path))
            logger.info("Saved best checkpoint at epoch %d (%.4f).", epoch, metric_value)
        elif not self.config.save_best_only:
            path = self.ckpt_dir / f"checkpoint_epoch_{epoch}.pt"
            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": self.model.state_dict(),
                    "metric": metric_value,
                },
                path,
            )
