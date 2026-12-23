"""Offline tests using a tiny random BERT and invented texts only."""

import io
import json
import os
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

os.environ["HF_HUB_OFFLINE"] = "1"

import torch
from transformers import BertConfig, BertModel, BertTokenizer

from rumor.__main__ import main
from rumor.data import write_csv
from rumor.model import RumorClassifier, encode, load_bundle, load_legacy, predict
from rumor.training import metrics


class ModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        temp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(temp.cleanup)
        cls.root = Path(temp.name)
        cls.encoder = cls.root / "encoder"
        cls.encoder.mkdir()
        tokens = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", *"星球书店湖泊一二三四"]
        vocab = cls.encoder / "vocab.txt"
        vocab.write_text("\n".join(tokens) + "\n", encoding="utf-8")
        cls.tokenizer = BertTokenizer(vocab_file=str(vocab))
        cls.tokenizer.save_pretrained(cls.encoder)
        cls.config = BertConfig(
            vocab_size=len(tokens),
            hidden_size=16,
            num_hidden_layers=1,
            num_attention_heads=2,
            intermediate_size=32,
            max_position_embeddings=128,
        )
        BertModel(cls.config).save_pretrained(cls.encoder)

    def test_padding_does_not_change_prediction(self):
        model = RumorClassifier(BertModel(self.config))
        model.train()
        self.assertFalse(model.bert.training)
        self.assertTrue(all(not p.requires_grad for p in model.bert.parameters()))
        ids, mask = encode(self.tokenizer, ["星球"])
        model.eval()
        with torch.no_grad():
            self.assertTrue(
                torch.allclose(model(ids, mask), model(ids[:, :4], mask[:, :4]), atol=1e-6)
            )

    def test_roc_uses_continuous_scores(self):
        report = metrics([0, 1, 0, 1], [0.1, 0.3, 0.2, 0.4])
        self.assertEqual(report["roc_auc"], 1.0)
        self.assertEqual(report["confusion_matrix"], [[2, 0], [2, 0]])
        self.assertEqual(report["f1"], 0.0)

    def test_legacy_state_and_unmasked_forward(self):
        original = RumorClassifier(BertModel(self.config)).eval()
        weights = self.root / "legacy.pth"
        torch.save(original.state_dict(), weights)
        restored, tokenizer = load_legacy(weights, str(self.encoder))
        ids, mask = encode(tokenizer, ["星球"])
        with torch.no_grad():
            hidden = original.bert(input_ids=ids, attention_mask=mask).last_hidden_state
            sequence, _ = original.lstm(hidden)
            weights = torch.softmax(original.attention(sequence), dim=1)
            expected = original.fc((weights * sequence).sum(dim=1)).squeeze(1)
            torch.testing.assert_close(restored(ids, mask), expected)

    def test_train_export_reload_and_predict(self):
        data = self.root / "synthetic.csv"
        output = self.root / "run"
        rows = [
            (prefix + number, label)
            for label, prefix in enumerate(["书店", "湖泊"])
            for number in "一二三四"
        ]
        write_csv(data, rows)
        with redirect_stdout(io.StringIO()):
            main(
                [
                    "train",
                    "--data",
                    str(data),
                    "--output",
                    str(output),
                    "--epochs",
                    "1",
                    "--encoder",
                    str(self.encoder),
                    "--device",
                    "cpu",
                    "--batch-size",
                    "3",
                ]
            )
        result = json.loads((output / "metrics.json").read_text(encoding="utf-8"))
        self.assertEqual(result["split_sizes"], {"train": 4, "validation": 2, "test": 2})
        self.assertEqual(result["best_epoch"], 1)
        self.assertTrue((output / "report.png").stat().st_size > 0)
        model, tokenizer = load_bundle(output)
        sample = predict(model, tokenizer, "书店，一！")
        self.assertEqual(sample, predict(model, tokenizer, "书店一"))
        self.assertTrue(0 <= sample["rumor_score"] <= 1)
        self.assertEqual(sample["class_name"], "谣言" if sample["rumor_score"] > 0.5 else "非谣言")
        with self.assertRaises(ValueError):
            predict(model, tokenizer, "！！！！")
        with redirect_stdout(io.StringIO()) as stdout:
            main(["predict", "--model", str(output), "--text", "书店一", "--device", "cpu"])
        self.assertEqual(json.loads(stdout.getvalue()), sample)
