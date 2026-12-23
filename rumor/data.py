"""Read explicitly labelled inputs and keep normalized duplicates together."""

import csv
import json
import random
import re
from collections.abc import Iterable, Iterator
from pathlib import Path

Example = tuple[str, int]


def normalize(text: str) -> str:
    """Use the same punctuation and whitespace policy at train and prediction time."""
    return " ".join(re.sub(r"[^\w\s]", "", text).split())


def _rows(path: Path, column: str) -> Iterator[Example]:
    with path.open(encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file, strict=True)
        fields = reader.fieldnames or []
        if len(set(fields)) != len(fields) or not {column, "label"} <= set(fields):
            raise ValueError(f"{path} requires unique '{column}' and 'label' columns")
        for row in reader:
            label = (row["label"] or "").strip()
            if label not in {"0", "1"} or row[column] is None or None in row:
                raise ValueError(f"{path}, line {reader.line_num}: invalid row or label")
            yield row[column], int(label)


def examples(
    files: list[Path], posts: Path | None = None, labels: Path | None = None
) -> Iterator[Example]:
    if (posts is None) != (labels is None):
        raise ValueError("Supply both --posts and --labels for JSON input")
    for path in files:
        yield from _rows(path, "text")
    if posts is not None and labels is not None:
        # Verification describes the account. Only a post-level label is meaningful here.
        for name, label in _rows(labels, "filename"):
            path = (posts / name).resolve()
            if path.parent != posts.resolve() or path.suffix.lower() != ".json":
                raise ValueError("Expected a JSON file directly inside --posts")
            with path.open(encoding="utf-8-sig") as file:
                post = json.load(file)
            if not isinstance(post, dict) or not isinstance(post.get("text"), str):
                raise ValueError(f"{path} requires a string 'text' field")
            yield post["text"], label


def clean(rows: Iterable[Example]) -> tuple[list[Example], dict[str, int]]:
    """Discard all copies of conflicting texts, regardless of input order."""
    unique: dict[str, Example] = {}
    conflicts: set[str] = set()
    total = empty = 0
    for raw, label in rows:
        total += 1
        text = normalize(raw)
        if not text:
            empty += 1
            continue
        key = text.replace(" ", "").casefold()
        if key in unique and unique[key][1] != label:
            conflicts.add(key)
        else:
            unique.setdefault(key, (text, label))

    samples = [row for key, row in unique.items() if key not in conflicts]
    if not samples:
        raise ValueError("No usable labelled texts remain after cleaning")
    return samples, {
        "input_rows": total,
        "empty_rows": empty,
        "repeated_rows": total - empty - len(unique),
        "conflicting_groups": len(conflicts),
        "kept_rows": len(samples),
        "positive_rows": sum(label for _, label in samples),
    }


def write_csv(path: Path, samples: list[Example]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["text", "label"])
        writer.writerows(samples)


def split(samples: list[Example], seed: int) -> dict[str, list[Example]]:
    """Allocate approximately 80/10/10 by class after cleaning."""
    rng = random.Random(seed)
    parts = {"train": [], "validation": [], "test": []}
    for label in (0, 1):
        group = sorted(row for row in samples if row[1] == label)
        if len(group) < 3:
            raise ValueError(f"Need at least three distinct texts for label {label}")
        rng.shuffle(group)
        count = max(1, round(len(group) / 10))
        parts["test"].extend(group[:count])
        parts["validation"].extend(group[count : 2 * count])
        parts["train"].extend(group[2 * count :])
    return parts
