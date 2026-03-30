"""Shared test fixtures."""

from __future__ import annotations

import pytest
import torch
from transformers import AutoTokenizer

from src.data.preprocessing import LabelEncoder
from src.models.classifier import TransformerClassifier


@pytest.fixture(scope="session")
def tokenizer():
    """Return a small, fast tokenizer for tests."""
    return AutoTokenizer.from_pretrained("distilbert-base-uncased")


@pytest.fixture(scope="session")
def label_encoder():
    encoder = LabelEncoder()
    encoder.fit(["negative", "neutral", "positive"])
    return encoder


@pytest.fixture(scope="session")
def classifier():
    """Return a small classifier for testing (on CPU)."""
    model = TransformerClassifier(
        model_name="distilbert-base-uncased",
        num_labels=3,
        dropout=0.1,
    )
    model.eval()
    return model


@pytest.fixture()
def sample_texts() -> list[str]:
    return [
        "I absolutely loved this product, it exceeded expectations!",
        "The item was okay, nothing special about it.",
        "Terrible experience, will never buy again.",
    ]


@pytest.fixture()
def sample_labels() -> list[str]:
    return ["positive", "neutral", "negative"]
