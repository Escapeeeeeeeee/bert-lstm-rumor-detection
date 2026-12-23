"""Train a classifier head, select on validation loss, then evaluate once."""

import json
import math
from functools import partial
from pathlib import Path

import torch
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    precision_recall_fscore_support,
    roc_auc_score,
)
from torch.utils.data import DataLoader
from transformers import BertModel, BertTokenizer

from .data import Example, clean, examples, split
from .model import MAX_LENGTH, RumorClassifier, encode, save_bundle


def collate(batch: list[Example], tokenizer: BertTokenizer):
    texts, labels = zip(*batch, strict=True)
    return *encode(tokenizer, list(texts)), torch.tensor(labels, dtype=torch.float32)


def run_epoch(model, batches, device, *, optimizer=None, scaler=None):
    training = optimizer is not None
    model.train(training)
    total_loss = 0.0
    targets, scores = [], []
    for ids, mask, labels in batches:
        if training:
            optimizer.zero_grad(set_to_none=True)
        with torch.set_grad_enabled(training):
            with torch.autocast(device.type, enabled=training and device.type == "cuda"):
                logits = model(ids.to(device), mask.to(device))
                loss = torch.nn.functional.binary_cross_entropy_with_logits(
                    logits, labels.to(device)
                )
            if not torch.isfinite(loss):
                raise FloatingPointError("Non-finite loss")
            if training:
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
        total_loss += loss.item() * len(labels)
        targets.extend(labels.int().tolist())
        scores.extend(logits.detach().float().sigmoid().cpu().tolist())

    accuracy = accuracy_score(targets, [score > 0.5 for score in scores])
    return {"loss": total_loss / len(targets), "accuracy": float(accuracy)}, targets, scores


def metrics(targets: list[int], scores: list[float]) -> dict:
    predictions = [int(score > 0.5) for score in scores]
    precision, recall, f1, _ = precision_recall_fscore_support(
        targets, predictions, average="binary", zero_division=0
    )
    return {
        "accuracy": float(accuracy_score(targets, predictions)),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "roc_auc": float(roc_auc_score(targets, scores)),
        "confusion_matrix": confusion_matrix(targets, predictions, labels=[0, 1]).tolist(),
    }


def train(
    data: Path,
    output: Path,
    encoder: str,
    epochs: int,
    batch_size: int,
    seed: int,
    device: str,
) -> dict:
    from .plots import plot_report

    if batch_size <= 0 or epochs <= 0:
        raise ValueError("Batch size and epoch count must be positive")
    if output.exists():
        raise FileExistsError("Choose a new output directory for each run")

    samples, audit = clean(examples([data]))
    parts = split(samples, seed)
    target_device = torch.device(device)
    torch.manual_seed(seed)
    tokenizer = BertTokenizer.from_pretrained(encoder, padding_side="right")
    bert = BertModel.from_pretrained(encoder, use_safetensors=True)
    if bert.config.max_position_embeddings < MAX_LENGTH:
        raise ValueError(f"The encoder must support at least {MAX_LENGTH} positions")
    model = RumorClassifier(bert).to(target_device)
    batches = {
        name: DataLoader(
            rows,
            batch_size=batch_size,
            shuffle=name == "train",
            collate_fn=partial(collate, tokenizer=tokenizer),
        )
        for name, rows in parts.items()
    }

    head = {key: value for key, value in model.named_parameters() if value.requires_grad}
    optimizer = torch.optim.Adam(head.values(), lr=1e-3)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, factor=0.1, patience=3)
    scaler = torch.amp.GradScaler("cuda", enabled=target_device.type == "cuda")

    output.mkdir(parents=True)
    history = []
    best_loss = math.inf
    for epoch in range(1, epochs + 1):
        training, _, _ = run_epoch(
            model, batches["train"], target_device, optimizer=optimizer, scaler=scaler
        )
        validation, _, _ = run_epoch(model, batches["validation"], target_device)
        scheduler.step(validation["loss"])
        history.append({"epoch": epoch, "train": training, "validation": validation})
        print(
            f"Epoch {epoch}/{epochs}  loss {training['loss']:.4f}  val_loss {validation['loss']:.4f}"
        )
        if validation["loss"] < best_loss:
            best_epoch = epoch
            best_loss = validation["loss"]
            # Only the recurrent layers, attention and classifier change during training.
            best_head = {key: value.detach().cpu().clone() for key, value in head.items()}

    with torch.no_grad():
        for key, value in head.items():
            value.copy_(best_head[key])
    save_bundle(model, tokenizer, output)
    _, targets, scores = run_epoch(model, batches["test"], target_device)
    result = {
        "seed": seed,
        "batch_size": batch_size,
        "max_length": MAX_LENGTH,
        "device": target_device.type,
        "learning_rate": optimizer.defaults["lr"],
        "encoder": encoder if not Path(encoder).exists() else "local",
        "audit": audit,
        "split_sizes": {name: len(rows) for name, rows in parts.items()},
        "history": history,
        "best_epoch": best_epoch,
        "test": metrics(targets, scores),
    }
    (output / "metrics.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    plot_report(output, samples, history, targets, scores, result["test"])
    return result
