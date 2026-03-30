"""Tests for the TransformerClassifier model."""

from __future__ import annotations

import torch

from src.models.classifier import ClassificationHead, TransformerClassifier


class TestClassificationHead:
    def test_output_shape(self):
        head = ClassificationHead(hidden_dim=64, num_labels=5, dropout=0.0)
        x = torch.randn(8, 64)
        out = head(x)
        assert out.shape == (8, 5)

    def test_different_num_labels(self):
        for n in [2, 10, 50]:
            head = ClassificationHead(hidden_dim=32, num_labels=n, dropout=0.0)
            out = head(torch.randn(4, 32))
            assert out.shape == (4, n)


class TestTransformerClassifier:
    def test_forward_without_labels(self, classifier, tokenizer):
        enc = tokenizer("Hello world", return_tensors="pt", padding="max_length", max_length=32)
        outputs = classifier(enc["input_ids"], attention_mask=enc["attention_mask"])
        assert "logits" in outputs
        assert outputs["logits"].shape == (1, 3)
        assert "loss" not in outputs

    def test_forward_with_labels(self, classifier, tokenizer):
        enc = tokenizer("Hello world", return_tensors="pt", padding="max_length", max_length=32)
        labels = torch.tensor([1])
        outputs = classifier(enc["input_ids"], attention_mask=enc["attention_mask"], labels=labels)
        assert "logits" in outputs
        assert "loss" in outputs
        assert outputs["loss"].dim() == 0  # scalar

    def test_freeze_unfreeze(self):
        model = TransformerClassifier(
            model_name="distilbert-base-uncased", num_labels=2, dropout=0.0
        )
        model.freeze_transformer()
        for p in model.transformer.parameters():
            assert not p.requires_grad

        model.unfreeze_transformer()
        for p in model.transformer.parameters():
            assert p.requires_grad

    def test_freeze_n_layers(self):
        model = TransformerClassifier(
            model_name="distilbert-base-uncased", num_labels=2, freeze_n_layers=2
        )
        layers = model._get_encoder_layers()
        # First 2 layers frozen
        for layer in layers[:2]:
            for p in layer.parameters():
                assert not p.requires_grad
        # Remaining layers trainable
        for layer in layers[2:]:
            for p in layer.parameters():
                assert p.requires_grad
