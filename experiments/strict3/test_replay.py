"""Regression checks for the published fixture. No GPU or downloads required."""
import copy
import hashlib
import json
import unittest
from pathlib import Path

from replay import reference, verify


class EvidenceTests(unittest.TestCase):
    def setUp(self):
        self.ref = reference()
        self.blob = bytes(1970688)
        self.ref["state"] = hashlib.sha256(self.blob).hexdigest()
        self.actual = copy.deepcopy(self.ref)

    def test_valid_structure(self):
        verify(self.ref, self.actual, self.blob)

    def test_task_binding(self):
        for key in ("worker", "nonce", "engine"):
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, "task"):
                other = copy.deepcopy(self.ref)
                other["task"][key] = "other"
                verify(self.ref, other, self.blob)

    def test_first_mismatch(self):
        for i, field in enumerate(("step", "offset", "loss", "gradient", "weights", "optimizer")):
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, f"step 17 {field}"):
                other = copy.deepcopy(self.ref)
                other["trace"][16][i] = None
                verify(self.ref, other, self.blob)

    def test_missing_step(self):
        self.actual["trace"].pop(63)
        with self.assertRaisesRegex(ValueError, "length"):
            verify(self.ref, self.actual, self.blob)

    def test_state_parts(self):
        for index in (0, 656896, 1313792):
            with self.subTest(index=index), self.assertRaisesRegex(ValueError, "state bytes"):
                damaged = bytearray(self.blob)
                damaged[index] ^= 1
                verify(self.ref, self.actual, damaged)

    def test_type_confusion(self):
        self.actual["trace"][0][0] = True
        with self.assertRaisesRegex(ValueError, "step 1 step"):
            verify(self.ref, self.actual, self.blob)

    def test_recorded_a100_faults(self):
        faults = json.loads(Path(__file__).with_name("faults.json").read_text())
        self.assertEqual(set(faults), {"batch", "skip", "weight", "moment"})
        for fault, example in faults.items():
            with self.subTest(fault=fault), self.assertRaisesRegex(ValueError, "step 17 "):
                self.actual["trace"][16] = example["step17"]
                verify(self.ref, self.actual, self.blob)

    def test_summary(self):
        rows = json.loads(Path(__file__).with_name("runs.json").read_text())
        self.assertEqual(len(rows), 8)
        self.assertEqual({row["state_sha256"] for row in rows}, {reference()["state"]})


if __name__ == "__main__":
    unittest.main()
