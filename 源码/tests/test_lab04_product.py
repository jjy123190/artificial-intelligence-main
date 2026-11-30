"""Website defaults, model identity and real metric isolation (no training)."""
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

from fastapi.testclient import TestClient
from backend.api import create_app
from backend.lab_four_product import ProductLabFourService
from backend.service import WebError

CORE = Path(__file__).resolve().parents[1] / "outputs/lab04"


class ProductWebsiteTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.service = ProductLabFourService(CORE)
        cls.snapshot = cls.service.snapshot()

    def test_default_regional_and_all_verified_256_options(self):
        from experiments.lab04.regional_web_audit import audit_regional
        snap = self.service.snapshot()
        self.assertEqual(snap["model"]["checkpoint_sha256"], audit_regional(CORE)["checkpoint_sha256"])
        self.assertEqual(snap["model"]["parameters"], 2494208)
        for shot, correct in [("1", 33467), ("5", 37189)]:
            self.assertEqual(snap["metrics"][shot]["correct"], correct)
            self.assertAlmostEqual(snap["metrics"][shot]["accuracy"], correct / 45000)
        expected = ["regional", "full", "baseline", "maml", "no_alignment", "no_mean", "no_variance", "no_update", "no_balance", "full_flip", "full_local", "full_flip_local", "maml_no_adapt"]
        self.assertEqual([m["id"] for m in snap["models"]], expected)
        self.assertEqual(snap["default_method"], "regional")
        self.assertEqual(snap["default_comparison"], ["regional", "baseline", "maml", "full"])
        self.assertTrue(all(m["embedding_dimensions"] == 256 for m in snap["models"]))
        source = self.service.references().snapshot()["results"]
        for model in snap["models"][1:]:
            self.assertEqual(model["metrics"], source[model["id"]])
            self.assertEqual(model["transductive"], model["id"] not in ("baseline", "maml", "maml_no_adapt"))
            self.assertEqual(model["balanced_queries"], model["id"] not in ("baseline", "maml", "maml_no_adapt", "no_balance"))
        snap["metrics"]["5"]["accuracy"] = 0
        self.assertGreater(self.service.snapshot()["metrics"]["5"]["accuracy"], .82)

    def test_ablation_contrasts_are_oriented_to_their_actual_reference(self):
        analysis = self.snapshot["analysis"]
        self.assertEqual(len(analysis["contrasts"]), 11)
        self.assertEqual(len(analysis["configurations"]), 9)
        self.assertEqual(analysis["reference"]["id"], "full")
        self.assertAlmostEqual(analysis["reference"]["metrics"]["5"]["accuracy"], 35016 / 45000)
        rows = {r["id"]: r for r in analysis["contrasts"]}
        removed = rows["no_update_vs_full"]["shots"]["5"]
        self.assertAlmostEqual(removed["delta"], (33782-35016)/45000)
        self.assertEqual((removed["wins"], removed["ties"], removed["losses"]), (110,66,424))
        self.assertLess(removed["ci95_high"], 0)
        mean = rows["no_mean_vs_full"]["shots"]["5"]
        self.assertLess(mean["ci95_low"], 0)
        self.assertGreater(mean["ci95_high"], 0)
        added = rows["full_flip_local_vs_full"]["shots"]["5"]
        self.assertAlmostEqual(added["delta"], (35478-35016)/45000)
        self.assertEqual((added["wins"],added["ties"],added["losses"]), (324,110,166))
        for row in analysis["contrasts"]:
            self.assertNotEqual(row["reference_id"], "regional")
            for values in row["shots"].values():
                self.assertAlmostEqual(values["delta"], values["variant"]["accuracy"]-values["reference"]["accuracy"])
                self.assertEqual(values["wins"]+values["ties"]+values["losses"],600)

    def test_task_distributions_match_raw_records_and_aggregate(self):
        import json
        from collections import Counter
        from backend.lab_four_product import correct_count_distribution
        snap = self.snapshot
        expected = {m["id"] for m in snap["models"]} | {"full"}
        self.assertEqual(set(snap["distributions"]), expected)
        models = {m["id"]: m for m in snap["models"]}
        models["full"] = snap["analysis"]["reference"]
        for method, shots in snap["distributions"].items():
            for shot, row in shots.items():
                with self.subTest(method=method, shot=shot):
                    self.assertEqual(len(row["counts"]), 76)
                    self.assertEqual(sum(row["counts"]), 600)
                    self.assertEqual(sum(i*n for i,n in enumerate(row["counts"])), models[method]["metrics"][shot]["correct"])
                    if method != "regional":
                        records = [json.loads(line) for line in (CORE.parent/"lab04_unified256"/f"test_{method}_{shot}shot.jsonl").read_text().splitlines()]
                        observed = Counter(r["correct"] for r in records)
                        self.assertEqual(row["counts"], [observed[i] for i in range(76)])
        metric = {"correct": 600 * 50}
        self.assertEqual(correct_count_distribution([50]*600, metric)["counts"][50], 600)
        for corrupt in ([50]*599, [50]*599 + [76], [50]*599 + [True], [49]*600):
            with self.assertRaises(ValueError): correct_count_distribution(corrupt, metric)

    def test_http_defaults_and_rejection_before_inference(self):
        app = create_app()
        service = Mock()
        service.snapshot.return_value = self.snapshot
        service.run.return_value = {"accepted": True}
        app.state.lab_four_product = service
        app.state.lab_four_live = service
        with TestClient(app) as client:
            self.assertEqual(client.get("/api/labs/lab04/product/snapshot").json(), self.snapshot)
            self.assertEqual(client.post("/api/labs/lab04/product/run", json={}).status_code, 200)
            service.run.assert_called_once_with({"method": "regional", "shots": 5, "seed": 20261124})
            service.run.reset_mock()
            for payload in [
                {"method": "unsupported"}, {"calibration": "full"}, {"artifact_dir": "elsewhere"},
                {"shots": 2}, {"shots": True}, {"shots": "5"}, {"seed": -1},
                {"seed": 2147483648}, {"seed": True}, {"seed": "1"},
            ]:
                with self.subTest(payload=payload):
                    self.assertEqual(client.post("/api/labs/lab04/product/run", json=payload).status_code, 422)
            service.run.assert_not_called()
            for model in self.snapshot["models"]:
                self.assertEqual(client.post("/api/labs/lab04/product/run", json={"method": model["id"]}).status_code, 200)

    def raw_task(self):
        # Balanced output can legitimately differ from each image's highest soft score.
        classes = [{"label": i, "wnid": f"c{i}", "name": f"class{i}"} for i in range(5)]
        support = [{"id": f"s{i}", "label": i // 5, "image_index": i} for i in range(25)]
        queries = []
        for i in range(75):
            truth = i // 15
            prediction = (truth + 1) % 5 if i % 15 == 0 else truth
            probs = [.05] * 5
            probs[truth] = .8
            queries.append({"id": f"q{i}", "label": truth, "prediction": prediction,
                            "correct": truth == prediction, "probabilities": probs,
                            "confidence": probs[prediction], "image_index": 25 + i})
        return {"artifact_revision": self.service._regional_revision,
                "checkpoint_sha256": self.snapshot["model"]["checkpoint_sha256"],
                "pool_hash": self.service._pool_hash, "classes": classes,
                "support": support, "query": queries, "accuracy": 70 / 75, "inference_ms": 1000}

    def test_adapter_preserves_labels_and_soft_scores(self):
        raw = self.raw_task()
        with patch("experiments.lab04.regional_web.run_regional_episode", return_value=raw) as predict, \
             patch.object(self.service, "thumbnail", return_value="data:image/jpeg;base64,fixture"):
            value = self.service.run({})
        predict.assert_called_once_with(self.service.artifacts, shots=5, seed=20261124)
        self.assertEqual(value["method"], "regional")
        self.assertEqual(value["compute"], "live")
        self.assertEqual(value["correct"], 70)
        self.assertEqual(value["queries"][0]["predicted_id"], "c1")
        self.assertEqual(value["queries"][0]["probabilities"], raw["query"][0]["probabilities"])
        self.assertEqual(value["queries"][0]["confidence"], .05)
        self.assertNotIn("formal", value)
        self.assertEqual(value["accuracy"], sum(q["correct"] for q in value["queries"]) / value["total"])
        self.assertNotEqual(value["accuracy"], self.snapshot["metrics"]["5"]["accuracy"])

    def test_changed_identity_and_invalid_scores_are_rejected(self):
        for field in ["artifact_revision", "checkpoint_sha256", "pool_hash", "probabilities"]:
            raw = self.raw_task()
            if field == "probabilities":
                raw["query"][0]["probabilities"][0] = float("nan")
            else:
                raw[field] = "0" * 64
            with self.subTest(field=field), \
                 patch("experiments.lab04.regional_web.run_regional_episode", return_value=raw), \
                 patch.object(self.service, "thumbnail", return_value="data:image/jpeg;base64,fixture"):
                with self.assertRaises(WebError) as caught:
                    self.service.run({})
                self.assertEqual(caught.exception.status, 503)
                self.assertFalse(self.service._slot.locked())

    def test_corrupt_image_identity_labels_and_confidence_are_rejected(self):
        from copy import deepcopy
        cases = {
            "duplicate_query": lambda r: r["query"][0].update(id=r["query"][1]["id"]),
            "wrong_correctness": lambda r: r["query"][0].update(correct=True),
            "wrong_confidence": lambda r: r["query"][0].update(confidence=.99),
            "invalid_latency": lambda r: r.update(inference_ms=-1),
            "unknown_class": lambda r: r["classes"][0].update(wnid=r["classes"][1]["wnid"]),
        }
        for label, change in cases.items():
            raw = deepcopy(self.raw_task())
            change(raw)
            with self.subTest(label=label), patch("experiments.lab04.regional_web.run_regional_episode", return_value=raw), patch.object(self.service,"thumbnail",return_value="data:image/jpeg;base64,fixture"):
                with self.assertRaises(WebError):
                    self.service.run({})
                self.assertFalse(self.service._slot.locked())

    def test_reference_models_use_their_own_scores_and_weights(self):
        for method in ("full", "baseline", "maml", "no_alignment", "no_mean", "no_variance", "no_update", "no_balance", "full_flip", "full_local", "full_flip_local", "maml_no_adapt"):
            selected = next(m for m in self.snapshot["models"] if m["id"] == method)
            raw_task = self.raw_task()
            classes = [{"id": c["wnid"], "name": c["name"]} for c in raw_task["classes"]]
            scores = [[.05, .05, .8, .05, .05] for _ in range(75)]
            queries = [{"id": q["id"], "image": "data:image/jpeg;base64,fixture", "target_id": "c" + str(q["label"]), "predicted_id": "c2", "correct": q["label"] == 2} for q in raw_task["query"]]
            raw = {"classes": classes, "support": [{"id": p["id"], "class_id": "c" + str(p["label"]), "image": "data:image/jpeg;base64,fixture"} for p in raw_task["support"]], "queries": queries, "scores": scores, "predictions": [2] * 75, "revision": self.service._reference_revision, "checkpoint_sha256": selected["checkpoint_sha256"], "accuracy": .2, "latency_ms": 100}
            with self.subTest(method=method), patch.object(self.service.references(), "run", return_value=raw) as inference:
                result = self.service.run({"method": method})
                inference.assert_called_once_with({"method": method, "shots": 5, "seed": 20261124})
                self.assertEqual(result["method"], method)
                self.assertNotIn("formal", result)
                self.assertEqual(result["compute"], "live")
                self.assertEqual(result["accuracy"], sum(q["correct"] for q in result["queries"]) / result["total"])
                self.assertEqual(result["checkpoint_sha256"], selected["checkpoint_sha256"])
                self.assertEqual(result["balanced_queries"], selected["balanced_queries"])
                self.assertEqual(result["decision_rule"], "score_argmax")
                self.assertEqual(result["queries"][0]["confidence"], .8)
                self.assertEqual(result["correct"], 15)

    def test_missing_artifacts_and_busy_are_clear(self):
        with TemporaryDirectory() as directory:
            with self.assertRaises(WebError) as caught:
                ProductLabFourService(Path(directory) / "lab04").snapshot()
            self.assertEqual(caught.exception.status, 503)
        self.service._slot.acquire()
        try:
            with self.assertRaises(WebError) as caught:
                self.service.run({})
            self.assertEqual(caught.exception.status, 429)
        finally:
            self.service._slot.release()


if __name__ == "__main__":
    unittest.main()
