"""Validation tests: run with  python -m unittest -v"""
import json
import random
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from vtf.pairs import mutate
from vtf.pipeline import build, plan_task_group, read_jsonl
from vtf.questions import choose_question, run_program
from vtf.spec import sample_spec, values_of


class TestPipeline(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.a = Path(cls.tmp.name) / "a"
        cls.b = Path(cls.tmp.name) / "b"
        cls.summary = build(cls.a, 60, seed=123)
        build(cls.b, 60, seed=123)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_same_seed_same_tasks(self):
        ta = (self.a / "candidates.jsonl").read_text()
        tb = (self.b / "candidates.jsonl").read_text()
        self.assertEqual(ta, tb)

    def test_same_seed_same_pixels(self):
        for t in read_jsonl(self.a / "candidates.jsonl")[:20]:
            pa = np.asarray(Image.open(self.a / t["image"]))
            pb = np.asarray(Image.open(self.b / t["image"]))
            self.assertTrue(np.array_equal(pa, pb), t["id"])

    def test_verifier_accepts_most_tasks(self):
        rate = self.summary["verified"] / self.summary["rendered"]
        self.assertGreater(rate, 0.6, self.summary)

    def test_no_pixel_disagreements(self):
        # Regression: line x-calibration once broke when one line hid another.
        for row in read_jsonl(self.a / "logs" / "validation.jsonl"):
            self.assertNotIn("pixel_disagrees_with_ground_truth", row["reasons"], row["id"])

    def test_verified_tasks_agree_with_pixels(self):
        for t in read_jsonl(self.a / "candidates.jsonl"):
            self.assertEqual(t["verification"]["pixel_answer"], t["answer_idx"], t["id"])

    def test_pairs_flip_answer(self):
        tasks = read_jsonl(self.a / "candidates.jsonl")
        pairs = {}
        for t in tasks:
            if t["pair_id"]:
                pairs.setdefault(t["pair_id"], []).append(t)
        full = [v for v in pairs.values() if len(v) == 2]
        self.assertGreater(len(full), 5)
        for a, b in full:
            self.assertNotEqual(a["answer"], b["answer"], a["pair_id"])
            sa = json.loads((self.a / a["spec"]).read_text())
            sb = json.loads((self.a / b["spec"]).read_text())
            diff = sum(x != y for ra, rb in zip(values_of(sa), values_of(sb)) for x, y in zip(ra, rb))
            self.assertEqual(diff, 1, a["pair_id"])


class TestPrograms(unittest.TestCase):
    def test_mutation_changes_answer_many_seeds(self):
        made = 0
        for seed in range(300):
            q, specs = plan_task_group(seed)
            if len(specs) == 2:
                made += 1
                a, _ = run_program(q, values_of(specs[0]))
                b, _ = run_program(q, values_of(specs[1]))
                self.assertNotEqual(a, b)
        self.assertGreater(made, 150)

    def test_mutate_is_pure(self):
        rng = random.Random(1)
        spec = sample_spec(rng, "bar", 2)
        q = choose_question(rng, spec)
        before = json.dumps(spec)
        mutate(spec, q)
        self.assertEqual(before, json.dumps(spec))


if __name__ == "__main__":
    unittest.main()
