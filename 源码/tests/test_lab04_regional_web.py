"""Regression checks for the regional web adapter; no training or evidence rewrites."""
from copy import deepcopy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch
from torch.nn import functional as F

from experiments.lab04 import regional_web_audit as audit
from experiments.lab04.regional_web import decision_scores
from experiments.lab04.prototype_restarts import predict_with_starts

ROOT = Path(__file__).resolve().parents[1]
CORE = ROOT / "outputs" / "lab04"


class RegionalScoreTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        g = torch.Generator().manual_seed(517)
        cls.support = F.normalize(torch.randn(2, 25, 32, generator=g), dim=-1)
        cls.query = F.normalize(torch.randn(2, 75, 32, generator=g), dim=-1)
        cls.labels = torch.arange(5).repeat_interleave(5).expand(2, -1)

    def test_scores_preserve_released_decisions_and_remain_soft(self):
        for rule in ("best", "average"):
            with self.subTest(rule=rule):
                predicted, scores = decision_scores(self.support, self.labels, self.query, rule)
                reference = predict_with_starts(self.support, self.labels, self.query, [rule])[rule]
                np.testing.assert_array_equal(predicted, reference)
                np.testing.assert_allclose(scores.sum(-1), 1, atol=1e-6)
                self.assertTrue(np.isfinite(scores).all())
                self.assertTrue(((scores > 0) & (scores < 1)).all())
                for task in predicted:
                    np.testing.assert_array_equal(np.bincount(task, minlength=5), [15] * 5)
                # Assignment uses class capacity and must not fabricate one-hot scores.
                self.assertTrue(np.any(predicted != scores.argmax(-1)))

    def test_tasks_are_isolated_and_query_order_does_not_change_answers(self):
        permutation = torch.randperm(75, generator=torch.Generator().manual_seed(9))
        for rule in ("best", "average"):
            together, scores = decision_scores(self.support, self.labels, self.query, rule)
            for i in range(2):
                solo, probabilities = decision_scores(self.support[i:i+1], self.labels[i:i+1], self.query[i:i+1], rule)
                np.testing.assert_array_equal(together[i], solo[0])
                np.testing.assert_allclose(scores[i], probabilities[0], atol=1e-5)
            reordered, probabilities = decision_scores(self.support, self.labels, self.query[:, permutation], rule)
            np.testing.assert_array_equal(reordered, together[:, permutation])
            np.testing.assert_allclose(probabilities, scores[:, permutation], atol=1e-5)

    def test_unknown_rule_is_rejected(self):
        with self.assertRaises(ValueError):
            decision_scores(self.support, self.labels, self.query, "unknown")


class RegionalEvidenceTests(unittest.TestCase):
    def test_published_scores_and_parameter_identity(self):
        value = audit.audit_regional(CORE)
        self.assertTrue(value["verified"])
        self.assertFalse(value["external_pretraining"])
        self.assertEqual(value["winner"], "augmented_kernel")
        self.assertEqual(value["model"]["parameters"], 2494208)
        self.assertEqual(value["test_tasks"], 1200)
        for row, correct in zip(value["rows"], (33467, 37189), strict=True):
            self.assertAlmostEqual(row["accuracy"], correct / 45000)
            self.assertEqual(row["episodes"], 600)
            self.assertEqual(row["decision_rule"], "balanced_capacity")
        value["rows"][0]["accuracy"] = 0
        self.assertGreater(audit.audit_regional(CORE)["rows"][0]["accuracy"], .7)

    def test_optional_absence_keeps_historical_revision(self):
        with tempfile.TemporaryDirectory() as temp:
            self.assertIsNone(audit.audit_regional(Path(temp) / "lab04"))
        self.assertEqual(audit.website_revision("legacy", None), "legacy")

    def test_revision_binds_new_adapter_source_and_evidence(self):
        with patch.object(audit, "digest", return_value="source-a"):
            first = audit.website_revision("legacy", {"artifact_revision": "model-a"})
        with patch.object(audit, "digest", return_value="source-b"):
            self.assertNotEqual(first, audit.website_revision("legacy", {"artifact_revision": "model-a"}))
        with patch.object(audit, "digest", return_value="source-a"):
            self.assertNotEqual(first, audit.website_revision("legacy", {"artifact_revision": "model-b"}))

    def test_tampered_report_and_model_identity_are_rejected(self):
        original_read = audit.read
        original_digest = audit.digest
        def changed_report(path):
            record = original_read(path)
            if Path(path).parent.name == "lab04_gpu_regional" and Path(path).name == "results.json":
                record["test"]["5"]["accuracy"] = .99
            return record
        with patch.object(audit, "read", side_effect=changed_report):
            with self.assertRaisesRegex(ValueError, "accuracy differs"):
                audit._audit_cached.__wrapped__(str(CORE), audit.observed(CORE))
        def changed_model(path):
            return "0" * 64 if Path(path).name == "medium.pt" else original_digest(path)
        with patch.object(audit, "digest", side_effect=changed_model):
            with self.assertRaisesRegex(ValueError, "checksum mismatch"):
                audit._audit_cached.__wrapped__(str(CORE), audit.observed(CORE))

    def test_prediction_capacity_and_task_identity_are_checked(self):
        rows = json.loads((CORE / "continued_episodes.json").read_bytes())["episodes"]
        tasks = audit.ordered_tasks(rows, 5, "test")
        values = json.loads((CORE.parent / "lab04_gpu_regional" / "test_predictions.json").read_bytes())["5"]
        corrupted = deepcopy(values)
        corrupted[0][0] = (corrupted[0][0] + 1) % 5
        with self.assertRaisesRegex(ValueError, "capacity"):
            audit.checked_predictions(corrupted, tasks)
        duplicated = deepcopy(tasks)
        duplicated[1]["episode"] = 0
        with self.assertRaisesRegex(ValueError, "duplicated"):
            audit.ordered_tasks(duplicated, 5, "test")
        wrong_class = deepcopy(tasks)
        wrong_class[0]["query_labels"][0] = 5
        with self.assertRaisesRegex(ValueError, "class/label"):
            audit.ordered_tasks(wrong_class, 5, "test")


if __name__ == "__main__":
    unittest.main()
