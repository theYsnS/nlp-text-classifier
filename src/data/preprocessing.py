"""Text preprocessing utilities for NLP classification pipeline."""

from __future__ import annotations

import re
from typing import TYPE_CHECKING

import numpy as np
from sklearn.preprocessing import LabelEncoder as _SkLabelEncoder

if TYPE_CHECKING:
    from transformers import PreTrainedTokenizerBase


# ---------------------------------------------------------------------------
# Text cleaning
# ---------------------------------------------------------------------------

_HTML_TAG_RE = re.compile(r"<[^>]+>")
_URL_RE = re.compile(r"https?://\S+|www\.\S+")
_EMAIL_RE = re.compile(r"\S+@\S+\.\S+")
_MULTI_SPACE_RE = re.compile(r"\s+")
_SPECIAL_CHAR_RE = re.compile(r"[^\w\s.,!?;:'\"-]")


def clean_text(text: str, *, lower: bool = True, strip_html: bool = True) -> str:
    """Apply a sequence of cleaning steps to raw text.

    Steps (in order):
        1. Strip HTML tags
        2. Remove URLs
        3. Remove e-mail addresses
        4. Remove non-standard special characters
        5. Collapse whitespace
        6. Optional lowercasing
    """
    if strip_html:
        text = _HTML_TAG_RE.sub(" ", text)
    text = _URL_RE.sub(" ", text)
    text = _EMAIL_RE.sub(" ", text)
    text = _SPECIAL_CHAR_RE.sub(" ", text)
    text = _MULTI_SPACE_RE.sub(" ", text).strip()
    if lower:
        text = text.lower()
    return text


# ---------------------------------------------------------------------------
# Tokenization wrapper
# ---------------------------------------------------------------------------


class TokenizerWrapper:
    """Thin wrapper around a HuggingFace tokenizer that applies cleaning
    before tokenization and exposes a consistent interface for the pipeline.
    """

    def __init__(
        self,
        tokenizer: PreTrainedTokenizerBase,
        max_length: int = 256,
        clean: bool = True,
        lower: bool = True,
    ) -> None:
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.clean = clean
        self.lower = lower

    def __call__(
        self,
        texts: str | list[str],
        *,
        return_tensors: str = "pt",
    ) -> dict[str, "np.ndarray"]:
        if isinstance(texts, str):
            texts = [texts]
        if self.clean:
            texts = [clean_text(t, lower=self.lower) for t in texts]
        return self.tokenizer(
            texts,
            padding="max_length",
            truncation=True,
            max_length=self.max_length,
            return_tensors=return_tensors,
        )


# ---------------------------------------------------------------------------
# Label encoding
# ---------------------------------------------------------------------------


class LabelEncoder:
    """Wraps sklearn LabelEncoder with convenience helpers."""

    def __init__(self) -> None:
        self._encoder = _SkLabelEncoder()
        self._fitted = False

    def fit(self, labels: list[str]) -> "LabelEncoder":
        self._encoder.fit(labels)
        self._fitted = True
        return self

    def transform(self, labels: list[str]) -> np.ndarray:
        if not self._fitted:
            raise RuntimeError("LabelEncoder has not been fitted. Call .fit() first.")
        return self._encoder.transform(labels)

    def inverse_transform(self, ids: np.ndarray | list[int]) -> np.ndarray:
        if not self._fitted:
            raise RuntimeError("LabelEncoder has not been fitted. Call .fit() first.")
        return self._encoder.inverse_transform(ids)

    @property
    def num_classes(self) -> int:
        if not self._fitted:
            raise RuntimeError("LabelEncoder has not been fitted. Call .fit() first.")
        return len(self._encoder.classes_)

    @property
    def classes(self) -> list[str]:
        if not self._fitted:
            raise RuntimeError("LabelEncoder has not been fitted. Call .fit() first.")
        return list(self._encoder.classes_)

    def label_to_id(self) -> dict[str, int]:
        return {label: idx for idx, label in enumerate(self.classes)}

    def id_to_label(self) -> dict[int, str]:
        return {idx: label for idx, label in enumerate(self.classes)}
