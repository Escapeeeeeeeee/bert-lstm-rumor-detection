"""CLI entry points. Data preparation only needs the Python standard library."""

import argparse
import csv
import json
from pathlib import Path

from .data import clean, examples, write_csv


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m rumor")
    commands = parser.add_subparsers(dest="command", required=True)
    prepare = commands.add_parser("prepare", help="Clean, audit and merge labelled sources")
    prepare.add_argument("files", type=Path, nargs="*", help="CSV with text,label columns")
    prepare.add_argument("--posts", type=Path, help="Directory of JSON posts")
    prepare.add_argument("--labels", type=Path, help="CSV mapping filename to label")
    prepare.add_argument("--output", type=Path, required=True)

    training = commands.add_parser("train", help="Fit, select and evaluate the classifier")
    training.add_argument("--data", type=Path, required=True)
    training.add_argument("--output", type=Path, required=True)
    training.add_argument("--encoder", help="Hugging Face model ID or local BERT directory")
    training.add_argument("--epochs", type=int, default=10)
    training.add_argument("--batch-size", type=int, default=64)
    training.add_argument("--seed", type=int, default=42)

    prediction = commands.add_parser("predict", help="Score a single text")
    source = prediction.add_mutually_exclusive_group(required=True)
    source.add_argument("--model", type=Path, help="Directory produced by train")
    source.add_argument("--legacy", type=Path, help="Trusted original .pth state_dict")
    prediction.add_argument("--encoder", help="BERT configuration and vocabulary for --legacy")
    prediction.add_argument("--text", required=True)
    for command in (training, prediction):
        command.add_argument(
            "--device", choices=["cpu", "cuda"], help="Default to CUDA if available"
        )

    args = parser.parse_args(argv)
    try:
        if args.command == "prepare":
            samples, audit = clean(examples(args.files, args.posts, args.labels))
            write_csv(args.output, samples)
            print(json.dumps(audit, indent=2))
            return

        import torch

        from .model import ENCODER, load_bundle, load_legacy, predict

        device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
        if device == "cuda" and not torch.cuda.is_available():
            parser.error("CUDA is unavailable. Try --device cpu")
        if args.command == "train":
            from .training import train

            result = train(
                args.data,
                args.output,
                args.encoder or ENCODER,
                args.epochs,
                args.batch_size,
                args.seed,
                device,
            )
            print(json.dumps(result["test"], indent=2))
        else:
            if args.model and args.encoder:
                parser.error("--model already includes its encoder and vocabulary")
            if args.legacy:
                model, tokenizer = load_legacy(args.legacy, args.encoder or ENCODER)
            else:
                model, tokenizer = load_bundle(args.model)
            print(json.dumps(predict(model.to(device), tokenizer, args.text), ensure_ascii=False))
    except (OSError, ValueError, csv.Error, FloatingPointError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
