"""Tests for the preprocessing module."""

from __future__ import annotations

import numpy as np
import pytest

from src.data.preprocessing import LabelEncoder, TokenizerWrapper, clean_text


class TestCleanText:
    def test_removes_html(self):
        assert "hello" in clean_text("<p>Hello</p>")

    def test_removes_urls(self):
        result = clean_text("Visit https://example.com for more")
        assert "https" not in result
        assert "example.com" not in result

    def test_removes_emails(self):
        result = clean_text("Contact user@example.com please")
        assert "@" not in result

    def test_lowercases(self):
        assert clean_text("HELLO WORLD") == "hello world"

    def test_no_lowercase(self):
        result = clean_text("HELLO", lower=False)
        assert result == "HELLO"

    def test_collapses_whitespace(self):
        result = clean_text("hello    world")
        assert result == "hello world"

    def test_empty_string(self):
        assert clean_text("") == ""

    def test_preserves_punctuation(self):
        result = clean_text("Hello, world! How are you?")
        assert "," in result
        assert "!" in result
        assert "?" in result


class TestTokenizerWrapper:
    def test_single_text(self, tokenizer):
        wrapper = TokenizerWrapper(tokenizer, max_length=32)
        output = wrapper("Hello world")
        assert "input_ids" in output
        assert output["input_ids"].shape[1] == 32

    def test_batch_texts(self, tokenizer):
        wrapper = TokenizerWrapper(tokenizer, max_length=32)
        output = wrapper(["Hello", "World"])
        assert output["input_ids"].shape == (2, 32)

    def test_applies_cleaning(self, tokenizer):
        wrapper = TokenizerWrapper(tokenizer, max_length=32, clean=True)
        output_clean = wrapper("<b>Hello</b>")
        output_raw = TokenizerWrapper(tokenizer, max_length=32, clean=False)("Hello")
        # Both should produce valid tensors
        assert output_clean["input_ids"].shape == output_raw["input_ids"].shape


class TestLabelEncoder:
    def test_fit_transform(self, label_encoder):
        result = label_encoder.transform(["positive", "negative"])
        assert len(result) == 2

    def test_inverse_transform(self, label_encoder):
        ids = label_encoder.transform(["positive", "negative"])
        labels = label_encoder.inverse_transform(ids)
        assert list(labels) == ["positive", "negative"]

    def test_num_classes(self, label_encoder):
        assert label_encoder.num_classes == 3

    def test_classes_list(self, label_encoder):
        assert set(label_encoder.classes) == {"negative", "neutral", "positive"}

    def test_not_fitted_raises(self):
        enc = LabelEncoder()
        with pytest.raises(RuntimeError, match="not been fitted"):
            enc.transform(["a"])

    def test_label_to_id_mapping(self, label_encoder):
        mapping = label_encoder.label_to_id()
        assert len(mapping) == 3
        assert all(isinstance(v, int) for v in mapping.values())

    def test_id_to_label_mapping(self, label_encoder):
        mapping = label_encoder.id_to_label()
        assert len(mapping) == 3
        assert all(isinstance(k, int) for k in mapping.keys())
