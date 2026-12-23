import json
import tempfile
import unittest
from pathlib import Path

from rumor.data import clean, examples, split, write_csv


class DataTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)

    def test_merge_by_name_and_exclude_conflicts(self):
        first = self.root / "first.csv"
        first.write_text(
            'id,label,text\n1,1,"天，空"\n2,0,湖泊\n3,0,！！！\n', encoding="utf-8-sig"
        )
        second = self.root / "second.csv"
        second.write_text("text,label\n天 空,1\n湖泊！,1\n湖泊,0\n", encoding="utf-8")
        samples, audit = clean(examples([first, second]))
        self.assertEqual(samples, [("天空", 1)])
        self.assertEqual(audit["empty_rows"], 1)
        self.assertEqual(audit["conflicting_groups"], 1)
        self.assertEqual(audit["repeated_rows"], 3)
        output = self.root / "clean" / "samples.csv"
        write_csv(output, samples)
        self.assertEqual(list(examples([output])), samples)
        with self.assertRaises(FileExistsError):
            write_csv(output, samples)

    def test_explicit_post_label_wins_over_metadata(self):
        post = {"text": "合成样例", "user": {"verified": True}}
        (self.root / "post.json").write_text(json.dumps(post), encoding="utf-8")
        mapping = self.root / "mapping.csv"
        mapping.write_text("filename,label\npost.json,1\n", encoding="utf-8")
        self.assertEqual(list(examples([], self.root, mapping)), [("合成样例", 1)])
        with self.assertRaises(ValueError):
            list(examples([], self.root))

    def test_bad_input_fails_before_training(self):
        path = self.root / "input.csv"
        for content in ("text,id\nx,0\n", "text,label\nx,2\n", "text,label\nx,1,0\n"):
            path.write_text(content, encoding="utf-8")
            with self.assertRaises(ValueError):
                list(examples([path]))
        with self.assertRaises(ValueError):
            clean([("空", 1), ("空", 0)])
        with self.assertRaises(ValueError):
            split([("独", 0)], 42)

    def test_split_is_reproducible_stratified_and_disjoint(self):
        rows = [(f"样例{i}", i % 2) for i in range(20)]
        parts = split(rows, 42)
        self.assertEqual(parts, split(rows[::-1], 42))
        self.assertEqual([len(part) for part in parts.values()], [16, 2, 2])
        for part in parts.values():
            self.assertEqual({label for _, label in part}, {0, 1})
        self.assertCountEqual([row for part in parts.values() for row in part], rows)
