"""Image-to-prediction website adapter for the frozen self-trained regional model.

Uses the upstream frozen extractor/kernel/rules. Exposes their actual scores for
inspection, with hard balanced-capacity decisions kept separate from argmax.
No teacher, training, task cherry-picking or query-label-dependent adaptation.
"""
from __future__ import annotations
from functools import lru_cache
from pathlib import Path
import time
import numpy as np
import torch
from torch.nn import functional as F

from .artifact_audit import audit_publication
from .data import sample_episode
from .inference import load_demo_pool, _INFERENCE_LOCK
from .multiscale_study import representation
from .prototype_restarts import smooth, initial_centers, balanced_weights, predict_with_starts
from .regional_kernel import RegionalClassifier, collect_regions, kernel_features
from .rotation_study import balanced_labels
from .regional_web_audit import audit_regional, website_revision


@lru_cache(maxsize=2)
def _classifier(directory, identity):
    return RegionalClassifier(Path(directory), "cpu")


@torch.inference_mode()
def decision_scores(s, labels, q, rule):
    """Expose the exact best/average-start soft scores before hard assignment."""
    if rule not in ("best", "average"):
        raise ValueError("Unsupported frozen regional decision rule")
    support, query = smooth(s, q)
    prior = 3 * (F.one_hot(labels, 5).to(s.dtype).transpose(1, 2) @ support)
    centers = initial_centers(query, F.normalize(prior, dim=-1))
    for _ in range(12):
        scores = query[:, None] @ centers.transpose(-1, -2)
        w = balanced_weights(scores / .08)
        centers = F.normalize(prior[:, None] + w.transpose(-1, -2) @ query[:, None], dim=-1)
    scores = query[:, None] @ centers.transpose(-1, -2)
    w = balanced_weights(scores / .08)
    objective = (w * (scores - .08 * w.clamp_min(1e-12).log())).sum((-1, -2))
    objective = objective + (prior[:, None] * centers).sum((-1, -2))
    probabilities = (scores / .08).softmax(-1)
    if rule == "best":
        probability = probabilities[torch.arange(len(s), device=s.device), objective.argmax(-1)]
    else:
        probability = ((objective / .35).softmax(-1)[:, :, None, None] * probabilities).sum(1)
    probs = probability.cpu().numpy()
    predictions = np.stack([balanced_labels(p, x) for p, x in zip(probs, q.cpu().numpy())])
    # Keep the UI adapter tied to the released decision implementation.
    reference = predict_with_starts(s, labels, q, [rule])[rule]
    if not np.array_equal(reference, predictions):
        raise ValueError("Regional website scores disagree with the released classifier")
    return predictions, probs


def run_regional_episode(artifact_dir, *, shots=1, seed=20261122):
    if type(shots) is not int or shots not in (1, 5) or type(seed) is not int or not 0 <= seed <= 2147483647:
        raise ValueError("Invalid regional episode parameters")
    core = Path(artifact_dir).resolve()
    with _INFERENCE_LOCK:
        torch.set_num_threads(2)
        published = audit_publication(core)
        regional = audit_regional(core)
        if regional is None:
            raise ValueError("Regional model has not been published")
        revision = website_revision(published["artifact_revision"], regional)
        pool = load_demo_pool(core)
        task = sample_episode(pool["labels"], np.random.default_rng(seed), shots=shots, queries=15)
        si, qi = task["support_indices"], task["query_indices"]
        support_labels = task["support_labels"]
        model = _classifier(str(core.parent / "lab04_gpu_regional"), regional["artifact_revision"])
        images = np.concatenate((pool["images"][si], pool["images"][qi]))
        started = time.perf_counter()
        with torch.inference_mode():
            view = model.views[str(shots)]
            embeddings = representation(model.extractor.collect(images, [view]), *view)
            patches = collect_regions(model.extractor.original.model, images, "cpu", model.kernel["grid"])
            joint = kernel_features(torch.from_numpy(embeddings)[None], torch.from_numpy(patches)[None], model.kernel)
            labels = torch.from_numpy(support_labels)[None].long()
            pred, probs = decision_scores(joint[:, :len(si)], labels, joint[:, len(si):], model.rules[str(shots)])
            features = joint[0].cpu().numpy().astype(np.float64)
        elapsed = (time.perf_counter() - started) * 1000
        prediction, probability = pred[0], probs[0]
        if not np.isfinite(features).all() or not np.isfinite(probability).all() or not np.allclose(probability.sum(1), 1., atol=1e-5):
            raise ValueError("Regional prediction is non-finite")
        # All predictions are final before query truth is read for scoring/labels.
        truth = task["query_labels"]
        classes = [{"label": c, "wnid": str(pool["class_wnids"][original]), "name": str(pool["class_names"][original])}
                   for c, original in enumerate(task["classes"])]
        support_features, query_features = features[:len(si)], features[len(si):]
        before = np.stack([support_features[support_labels == c].mean(0) for c in range(5)])
        # These centers are an explanatory projection, not all of the multi-start classifier.
        after = np.stack([np.concatenate((support_features[support_labels == c], query_features[prediction == c])).mean(0)
                          for c in range(5)])
        supports = []
        for position, index in enumerate(si):
            label = int(support_labels[position]);feature = support_features[position].tolist()
            supports.append({"id": str(pool["ids"][index]), "label": label, "class_name": classes[label]["name"],
                             "feature": feature, "feature_before": feature, "feature_after": feature, "image_index": int(index)})
        queries = []
        for position, index in enumerate(qi):
            label, answer = int(truth[position]), int(prediction[position]);feature = query_features[position].tolist()
            queries.append({"id": str(pool["ids"][index]), "label": label, "class_name": classes[label]["name"],
                            "prediction": answer, "prediction_name": classes[answer]["name"], "correct": answer == label,
                            "probabilities": probability[position].tolist(), "confidence": float(probability[position, answer]),
                            "feature": feature, "feature_before": feature, "feature_after": feature, "image_index": int(index)})
        current = audit_regional(core)
        if current is None or current["artifact_revision"] != regional["artifact_revision"]:
            raise ValueError("Regional artifacts changed during inference")
        if audit_publication(core)["artifact_revision"] != published["artifact_revision"]:
            raise ValueError("Original artifacts changed during inference")
        return {"schema_version": 1, "study_id": "v2", "artifact_revision": revision, "shots": shots, "seed": seed,
                "method": "calibrated", "calibration": "regional", "ways": 5, "queries_per_class": 15,
                "accuracy": float(np.mean(prediction == truth)), "correct": int(np.sum(prediction == truth)), "total": 75,
                "inference_ms": elapsed, "transductive": True, "metric": "regional_kernel_multistart",
                "decision_rule": "balanced_capacity", "classes": classes, "class_names": [c["name"] for c in classes],
                "support": supports, "query": queries, "prototypes_before": before.tolist(), "prototypes_after": after.tolist(),
                "prototype_role": "descriptive_class_centers", "feature_motion": "unchanged",
                "config": {"balanced_queries": True, "regional_kernel": model.kernel, "views": view,
                           "restart_rule": model.rules[str(shots)], "external_pretraining": False,
                           "backbone_widths": regional["model"]["widths"], "parameters": regional["model"]["parameters"],
                           "backbone_parameters": regional["model"]["backbone_parameters"],
                           "head_parameters": regional["model"]["head_parameters"], "device": "cpu"},
                "checkpoint_sha256": regional["checkpoint_sha256"], "pool_hash": published["core"]["demo_pool"]["sha256"],
                "probability_note": "actual multi-start softmax model scores before balanced assignment, not calibrated probabilities"}
