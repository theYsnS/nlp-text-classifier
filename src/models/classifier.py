"""Transformer-based text classifier with a custom classification head."""

from __future__ import annotations

import logging
from typing import Any

import torch
import torch.nn as nn
from transformers import AutoConfig, AutoModel

logger = logging.getLogger(__name__)

# Models whose hidden size is accessed via ``config.hidden_size``.
_SUPPORTED_ARCHS = {
    "bert",
    "distilbert",
    "roberta",
    "xlm-roberta",
    "albert",
    "electra",
    "deberta",
    "deberta-v2",
}


class ClassificationHead(nn.Module):
    """Two-layer MLP classification head with dropout and GELU activation."""

    def __init__(self, hidden_dim: int, num_labels: int, dropout: float = 0.3) -> None:
        super().__init__()
        self.dense = nn.Linear(hidden_dim, hidden_dim)
        self.activation = nn.GELU()
        self.dropout = nn.Dropout(dropout)
        self.out_proj = nn.Linear(hidden_dim, num_labels)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        x = self.dropout(features)
        x = self.dense(x)
        x = self.activation(x)
        x = self.dropout(x)
        return self.out_proj(x)


class TransformerClassifier(nn.Module):
    """Wraps any HuggingFace encoder model with a custom classification head.

    Parameters
    ----------
    model_name : str
        HuggingFace model identifier (e.g. ``"bert-base-uncased"``).
    num_labels : int
        Number of target classes.
    dropout : float
        Dropout probability in the classification head.
    classifier_hidden_dim : int | None
        Hidden dimension for the classification MLP.  Defaults to the
        transformer's hidden size.
    freeze_base : bool
        If ``True``, freeze **all** transformer parameters.
    freeze_n_layers : int
        Freeze the first *n* transformer layers (embeddings + encoder layers).
        Ignored when ``freeze_base`` is ``True``.
    """

    def __init__(
        self,
        model_name: str = "distilbert-base-uncased",
        num_labels: int = 2,
        dropout: float = 0.3,
        classifier_hidden_dim: int | None = None,
        freeze_base: bool = False,
        freeze_n_layers: int = 0,
    ) -> None:
        super().__init__()
        self.config = AutoConfig.from_pretrained(model_name)
        self.transformer = AutoModel.from_pretrained(model_name, config=self.config)
        self.model_name = model_name
        self.num_labels = num_labels

        hidden_size: int = self.config.hidden_size
        head_dim = classifier_hidden_dim or hidden_size
        if head_dim != hidden_size:
            self.projection = nn.Linear(hidden_size, head_dim)
        else:
            self.projection = nn.Identity()

        self.classifier = ClassificationHead(head_dim, num_labels, dropout=dropout)

        if freeze_base:
            self.freeze_transformer()
        elif freeze_n_layers > 0:
            self.freeze_layers(freeze_n_layers)

        total = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        logger.info(
            "Model initialised: %s | total params: %s | trainable: %s (%.1f%%)",
            model_name,
            f"{total:,}",
            f"{trainable:,}",
            100.0 * trainable / total if total else 0,
        )

    # ------------------------------------------------------------------
    # Freezing helpers
    # ------------------------------------------------------------------

    def freeze_transformer(self) -> None:
        """Freeze all parameters in the transformer backbone."""
        for param in self.transformer.parameters():
            param.requires_grad = False

    def unfreeze_transformer(self) -> None:
        """Unfreeze all parameters in the transformer backbone."""
        for param in self.transformer.parameters():
            param.requires_grad = True

    def freeze_layers(self, n: int) -> None:
        """Freeze embeddings and the first *n* encoder layers."""
        # Freeze embeddings
        if hasattr(self.transformer, "embeddings"):
            for param in self.transformer.embeddings.parameters():
                param.requires_grad = False
        # Freeze encoder layers
        encoder_layers = self._get_encoder_layers()
        for layer in encoder_layers[:n]:
            for param in layer.parameters():
                param.requires_grad = False
        logger.info("Froze embeddings + first %d encoder layers.", n)

    def _get_encoder_layers(self) -> nn.ModuleList:
        """Return the list of encoder (transformer) layers regardless of arch."""
        if hasattr(self.transformer, "encoder") and hasattr(self.transformer.encoder, "layer"):
            return self.transformer.encoder.layer
        if hasattr(self.transformer, "transformer") and hasattr(
            self.transformer.transformer, "layer"
        ):
            return self.transformer.transformer.layer  # DistilBERT
        if hasattr(self.transformer, "layer"):
            return self.transformer.layer
        logger.warning("Could not detect encoder layers for layer freezing.")
        return nn.ModuleList()

    # ------------------------------------------------------------------
    # Forward
    # ------------------------------------------------------------------

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        labels: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        outputs = self.transformer(input_ids=input_ids, attention_mask=attention_mask)

        # Use [CLS] token representation (first token).
        if hasattr(outputs, "last_hidden_state"):
            cls_output = outputs.last_hidden_state[:, 0, :]
        else:
            cls_output = outputs[0][:, 0, :]

        projected = self.projection(cls_output)
        logits = self.classifier(projected)

        result: dict[str, torch.Tensor] = {"logits": logits}
        if labels is not None:
            loss_fn = nn.CrossEntropyLoss()
            result["loss"] = loss_fn(logits, labels)
        return result
