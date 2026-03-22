"""BERT-based text classification with fine-tuning support."""

from __future__ import annotations

from dataclasses import dataclass, field

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset


@dataclass
class ClassifierConfig:
    pretrained_model: str = "bert-base-uncased"
    num_labels: int = 2
    max_length: int = 512
    dropout: float = 0.1
    learning_rate: float = 2e-5
    epochs: int = 3
    batch_size: int = 16
    warmup_ratio: float = 0.1
    label_names: list[str] = field(default_factory=list)


class TextClassificationDataset(Dataset):
    """Simple dataset wrapping encoded texts and labels."""

    def __init__(
        self,
        encodings: dict[str, torch.Tensor],
        labels: list[int],
    ) -> None:
        self.encodings = encodings
        self.labels = labels

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        item = {k: v[idx] for k, v in self.encodings.items()}
        item["labels"] = torch.tensor(self.labels[idx], dtype=torch.long)
        return item


class BertTextClassifier(nn.Module):
    """Thin wrapper around a HuggingFace BERT for sequence classification.

    Designed so that the heavy ``transformers`` import only happens when
    ``build()`` is called, keeping the module importable in lightweight
    environments.
    """

    def __init__(self, config: ClassifierConfig | None = None) -> None:
        super().__init__()
        self.config = config or ClassifierConfig()
        self._model: nn.Module | None = None
        self._tokenizer = None

    def build(self) -> None:
        """Lazily construct the underlying HF model and tokenizer."""
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self._tokenizer = AutoTokenizer.from_pretrained(self.config.pretrained_model)
        self._model = AutoModelForSequenceClassification.from_pretrained(
            self.config.pretrained_model,
            num_labels=self.config.num_labels,
        )

    # ------------------------------------------------------------------

    @property
    def tokenizer(self):
        if self._tokenizer is None:
            raise RuntimeError("Call build() before using the classifier.")
        return self._tokenizer

    @property
    def model(self) -> nn.Module:
        if self._model is None:
            raise RuntimeError("Call build() before using the classifier.")
        return self._model

    # ------------------------------------------------------------------

    def tokenize(self, texts: list[str]) -> dict[str, torch.Tensor]:
        return self.tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=self.config.max_length,
            return_tensors="pt",
        )

    def forward(self, **kwargs) -> torch.Tensor:
        return self.model(**kwargs)

    # ------------------------------------------------------------------
    # Convenience helpers
    # ------------------------------------------------------------------

    def make_dataloader(
        self, texts: list[str], labels: list[int], shuffle: bool = True
    ) -> DataLoader:
        encodings = self.tokenize(texts)
        ds = TextClassificationDataset(encodings, labels)
        return DataLoader(ds, batch_size=self.config.batch_size, shuffle=shuffle)

    @torch.no_grad()
    def predict(self, texts: list[str]) -> list[int]:
        """Return predicted label indices for a batch of texts."""
        self.model.eval()
        inputs = self.tokenize(texts)
        device = next(self.model.parameters()).device
        inputs = {k: v.to(device) for k, v in inputs.items()}
        outputs = self.model(**inputs)
        return outputs.logits.argmax(dim=-1).cpu().tolist()

    def save_pretrained(self, path: str) -> None:
        self.model.save_pretrained(path)
        self.tokenizer.save_pretrained(path)

    @classmethod
    def from_pretrained(cls, path: str, config: ClassifierConfig | None = None) -> BertTextClassifier:
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        obj = cls(config)
        obj._tokenizer = AutoTokenizer.from_pretrained(path)
        obj._model = AutoModelForSequenceClassification.from_pretrained(path)
        return obj
