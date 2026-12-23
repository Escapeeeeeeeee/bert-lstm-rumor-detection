"""The original classifier layout, with padding-aware pooling for new runs."""

from pathlib import Path

import torch
from safetensors.torch import load_file, save_file
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence
from transformers import BertConfig, BertModel, BertTokenizer

from .data import normalize

ENCODER = "google-bert/bert-base-chinese"
MAX_LENGTH = 120
LABELS = ("非谣言", "谣言")


class RumorClassifier(nn.Module):
    def __init__(self, bert: BertModel, *, legacy: bool = False):
        super().__init__()
        # Keep these attribute names compatible with the original state_dict.
        self.bert = bert.requires_grad_(False).eval()
        self.lstm = nn.LSTM(
            bert.config.hidden_size,
            256,
            num_layers=2,
            bidirectional=True,
            batch_first=True,
            dropout=0.5,
        )
        self.attention = nn.Linear(512, 1)
        self.fc = nn.Linear(512, 1)
        self.dropout = nn.Dropout(0.5)
        self.legacy = legacy

    def train(self, mode: bool = True):
        super().train(mode)
        # Disable BERT's own dropout even while optimizing the classification head.
        self.bert.eval()
        return self

    def forward(self, input_ids, attention_mask):
        hidden = self.bert(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        if self.legacy:
            # Historical weights were trained with fixed-length unmasked pooling.
            sequence, _ = self.lstm(hidden)
            scores = self.attention(sequence)
        else:
            lengths = attention_mask.sum(dim=1).cpu()
            packed = pack_padded_sequence(hidden, lengths, batch_first=True, enforce_sorted=False)
            output, _ = self.lstm(packed)
            sequence, _ = pad_packed_sequence(output, batch_first=True, total_length=hidden.size(1))
            scores = self.attention(sequence).masked_fill(
                ~attention_mask.bool().unsqueeze(-1), -torch.inf
            )

        pooled = (scores.softmax(dim=1) * sequence).sum(dim=1)
        return self.fc(self.dropout(pooled)).squeeze(-1)


def encode(tokenizer: BertTokenizer, texts: list[str]):
    inputs = tokenizer(
        texts,
        truncation=True,
        padding="max_length",
        max_length=MAX_LENGTH,
        return_tensors="pt",
    )
    return inputs["input_ids"], inputs["attention_mask"]


def save_bundle(model: RumorClassifier, tokenizer: BertTokenizer, directory: Path) -> None:
    model.bert.config.save_pretrained(directory)
    tokenizer.save_pretrained(directory)
    save_file(model.state_dict(), directory / "classifier.safetensors")


def load_bundle(directory: Path):
    config = BertConfig.from_pretrained(directory, local_files_only=True)
    tokenizer = BertTokenizer.from_pretrained(
        directory, local_files_only=True, padding_side="right"
    )
    model = RumorClassifier(BertModel(config))
    model.load_state_dict(load_file(directory / "classifier.safetensors"))
    return model.eval(), tokenizer


def load_legacy(weights: Path, encoder: str = ENCODER):
    """Load only the original tensor state_dict. Never retry with unrestricted pickle."""
    config = BertConfig.from_pretrained(encoder)
    tokenizer = BertTokenizer.from_pretrained(encoder, padding_side="right")
    model = RumorClassifier(BertModel(config), legacy=True)
    model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
    return model.eval(), tokenizer


@torch.inference_mode()
def predict(model: RumorClassifier, tokenizer: BertTokenizer, text: str) -> dict:
    # Preserve the original interactive demo's raw text input in legacy mode.
    text = text if model.legacy else normalize(text)
    if not text.strip():
        raise ValueError("Enter non-empty text")
    device = next(model.parameters()).device
    ids, mask = encode(tokenizer, [text])
    score = model(ids.to(device), mask.to(device)).sigmoid().item()
    label = int(score >= 0.5) if model.legacy else int(score > 0.5)
    return {"label": label, "class_name": LABELS[label], "rumor_score": score}
