"""Classification metrics for evaluation and logging."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)


@dataclass
class ClassificationMetrics:
    """Container for computed classification metrics."""

    accuracy: float
    precision_micro: float
    precision_macro: float
    precision_weighted: float
    recall_micro: float
    recall_macro: float
    recall_weighted: float
    f1_micro: float
    f1_macro: float
    f1_weighted: float
    confusion_matrix: np.ndarray
    report: str
    per_class: dict[str, dict[str, float]] = field(default_factory=dict)

    def to_flat_dict(self) -> dict[str, float]:
        """Return a flat dictionary suitable for MLflow logging."""
        return {
            "accuracy": self.accuracy,
            "precision_micro": self.precision_micro,
            "precision_macro": self.precision_macro,
            "precision_weighted": self.precision_weighted,
            "recall_micro": self.recall_micro,
            "recall_macro": self.recall_macro,
            "recall_weighted": self.recall_weighted,
            "f1_micro": self.f1_micro,
            "f1_macro": self.f1_macro,
            "f1_weighted": self.f1_weighted,
        }


def compute_metrics(
    y_true: list[int] | np.ndarray,
    y_pred: list[int] | np.ndarray,
    label_names: list[str] | None = None,
    zero_division: int = 0,
) -> ClassificationMetrics:
    """Compute a comprehensive set of classification metrics.

    Parameters
    ----------
    y_true : array-like
        Ground-truth labels.
    y_pred : array-like
        Predicted labels.
    label_names : list[str] | None
        Optional human-readable class names for the classification report.
    zero_division : int
        Value to return for metrics with zero denominator.

    Returns
    -------
    ClassificationMetrics
        Dataclass with all computed metrics.
    """
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)

    report_str = classification_report(
        y_true,
        y_pred,
        target_names=label_names,
        zero_division=zero_division,
    )

    report_dict: dict[str, dict[str, float]] = {}
    if label_names is not None:
        raw = classification_report(
            y_true,
            y_pred,
            target_names=label_names,
            output_dict=True,
            zero_division=zero_division,
        )
        report_dict = {
            name: {k: v for k, v in vals.items() if isinstance(v, float)}
            for name, vals in raw.items()
            if name in label_names
        }

    return ClassificationMetrics(
        accuracy=float(accuracy_score(y_true, y_pred)),
        precision_micro=float(
            precision_score(y_true, y_pred, average="micro", zero_division=zero_division)
        ),
        precision_macro=float(
            precision_score(y_true, y_pred, average="macro", zero_division=zero_division)
        ),
        precision_weighted=float(
            precision_score(y_true, y_pred, average="weighted", zero_division=zero_division)
        ),
        recall_micro=float(
            recall_score(y_true, y_pred, average="micro", zero_division=zero_division)
        ),
        recall_macro=float(
            recall_score(y_true, y_pred, average="macro", zero_division=zero_division)
        ),
        recall_weighted=float(
            recall_score(y_true, y_pred, average="weighted", zero_division=zero_division)
        ),
        f1_micro=float(f1_score(y_true, y_pred, average="micro", zero_division=zero_division)),
        f1_macro=float(f1_score(y_true, y_pred, average="macro", zero_division=zero_division)),
        f1_weighted=float(
            f1_score(y_true, y_pred, average="weighted", zero_division=zero_division)
        ),
        confusion_matrix=confusion_matrix(y_true, y_pred),
        report=report_str,
        per_class=report_dict,
    )
