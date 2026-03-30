"""PyTorch Dataset for text classification with augmentation support."""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset
from transformers import PreTrainedTokenizerBase

from src.data.preprocessing import LabelEncoder, clean_text


# ---------------------------------------------------------------------------
# Data augmentation helpers
# ---------------------------------------------------------------------------

# Optional NLTK import -- gracefully degrade if not installed.
try:
    from nltk.corpus import wordnet

    _HAS_WORDNET = True
except ImportError:
    _HAS_WORDNET = False


def _synonym_replacement(text: str, n: int = 1) -> str:
    """Replace up to *n* words with WordNet synonyms."""
    if not _HAS_WORDNET:
        return text
    words = text.split()
    if len(words) == 0:
        return text
    new_words = list(words)
    candidates = [w for w in words if wordnet.synsets(w)]
    random.shuffle(candidates)
    replacements = 0
    for word in candidates:
        if replacements >= n:
            break
        synsets = wordnet.synsets(word)
        if not synsets:
            continue
        lemmas = synsets[0].lemmas()
        synonyms = [l.name().replace("_", " ") for l in lemmas if l.name().lower() != word.lower()]
        if synonyms:
            synonym = random.choice(synonyms)
            new_words = [synonym if w == word else w for w in new_words]
            replacements += 1
    return " ".join(new_words)


def _random_deletion(text: str, p: float = 0.1) -> str:
    """Randomly delete words with probability *p*."""
    words = text.split()
    if len(words) <= 1:
        return text
    remaining = [w for w in words if random.random() > p]
    return " ".join(remaining) if remaining else random.choice(words)


def _random_swap(text: str, n: int = 1) -> str:
    """Randomly swap *n* pairs of words."""
    words = text.split()
    if len(words) < 2:
        return text
    new_words = list(words)
    for _ in range(n):
        i, j = random.sample(range(len(new_words)), 2)
        new_words[i], new_words[j] = new_words[j], new_words[i]
    return " ".join(new_words)


def back_translation_placeholder(text: str) -> str:
    """Placeholder for back-translation augmentation.

    In production this would call a translation API (e.g. MarianMT) to
    translate text to a pivot language and back.  Here we return the
    original text so the pipeline remains functional without extra models.
    """
    return text


_AUGMENT_FNS = {
    "synonym": _synonym_replacement,
    "deletion": _random_deletion,
    "swap": _random_swap,
    "back_translation": back_translation_placeholder,
}


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------


def load_dataframe(path: str | Path) -> pd.DataFrame:
    """Load a CSV or JSON/JSONL file into a DataFrame."""
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix == ".csv":
        return pd.read_csv(path)
    if suffix in {".json", ".jsonl"}:
        return pd.read_json(path, lines=suffix == ".jsonl")
    raise ValueError(f"Unsupported file format: {suffix}. Use .csv, .json, or .jsonl.")


def split_dataframe(
    df: pd.DataFrame,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = 42,
    stratify_col: str | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split a DataFrame into train / val / test sets with optional stratification."""
    from sklearn.model_selection import train_test_split

    stratify = df[stratify_col] if stratify_col else None
    train_val, test = train_test_split(
        df, test_size=test_ratio, random_state=seed, stratify=stratify
    )
    relative_val = val_ratio / (1.0 - test_ratio)
    stratify_tv = train_val[stratify_col] if stratify_col else None
    train, val = train_test_split(
        train_val, test_size=relative_val, random_state=seed, stratify=stratify_tv
    )
    return train.reset_index(drop=True), val.reset_index(drop=True), test.reset_index(drop=True)


# ---------------------------------------------------------------------------
# PyTorch Dataset
# ---------------------------------------------------------------------------


class TextClassificationDataset(Dataset):
    """PyTorch Dataset wrapping tokenized texts and integer labels.

    Parameters
    ----------
    texts : list[str]
        Raw text samples.
    labels : list[int]
        Integer-encoded labels.
    tokenizer : PreTrainedTokenizerBase
        HuggingFace tokenizer instance.
    max_length : int
        Maximum token sequence length.
    augment : bool
        Whether to apply random text augmentation during ``__getitem__``.
    augment_methods : list[str] | None
        Which augmentation methods to sample from.  Defaults to
        ``["synonym", "deletion", "swap"]``.
    """

    def __init__(
        self,
        texts: list[str],
        labels: list[int],
        tokenizer: PreTrainedTokenizerBase,
        max_length: int = 256,
        augment: bool = False,
        augment_methods: list[str] | None = None,
    ) -> None:
        if len(texts) != len(labels):
            raise ValueError(
                f"texts and labels must have the same length, got {len(texts)} vs {len(labels)}"
            )
        self.texts = texts
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.augment = augment
        self.augment_methods = augment_methods or ["synonym", "deletion", "swap"]

    def __len__(self) -> int:
        return len(self.texts)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        text = clean_text(self.texts[idx])

        if self.augment and random.random() > 0.5:
            method = random.choice(self.augment_methods)
            fn = _AUGMENT_FNS.get(method)
            if fn is not None:
                text = fn(text)

        encoding = self.tokenizer(
            text,
            padding="max_length",
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt",
        )

        return {
            "input_ids": encoding["input_ids"].squeeze(0),
            "attention_mask": encoding["attention_mask"].squeeze(0),
            "labels": torch.tensor(self.labels[idx], dtype=torch.long),
        }
