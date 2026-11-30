"""Audit the teammate's frozen regional release for website consumption.

Separate from the historical publication: never rewrite its model/config/results.
Recompute every paired score from stored predictions; no test images or training.
"""
from __future__ import annotations
from copy import deepcopy
from functools import lru_cache
import hashlib
import json
import math
from pathlib import Path
import statistics

FILES = (
    "results.json", "validation_lock.json", "plan.json", "training.json",
    "medium.pt", "spatial_metric.pt", "base_transform.npz", "test_predictions.json",
    "val_augmented.npz", "val_rotation_views.npz", "val_regional.npz",
    "val_augmented_kernel.npz", "val_regional_kernel.npz",
)
SOURCES = ("regional_study.py", "regional_kernel.py", "prototype_restarts.py",
           "multiscale_study.py", "evaluate_gpu_tracks.py", "rotation_study.py", "gpu_metric.py")
REFERENCES = ("continued_episodes.json", "continued_validation_tasks.jsonl", "episodes.json", "dataset_manifest.json")
LABEL = "增强模型＋图像局部匹配"


def read(path):
    return json.loads(Path(path).read_bytes())


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def summary(values):
    if len(values) != 600 or any(not math.isfinite(v) for v in values):
        raise ValueError("Regional release requires 600 finite episode scores per shot")
    mean = statistics.mean(values)
    ci = 1.96 * statistics.stdev(values) / math.sqrt(len(values))
    return {"accuracy": mean, "ci95": ci, "episodes": len(values)}


def paired(values, reference):
    d = [a - b for a, b in zip(values, reference, strict=True)]
    stats = summary(d)
    return {"mean": stats["accuracy"], "ci95": stats["ci95"],
            "wins": sum(x > 0 for x in d), "ties": sum(x == 0 for x in d), "losses": sum(x < 0 for x in d)}


def checked_predictions(predictions, tasks):
    if not isinstance(predictions, list) or len(predictions) != 600 or len(tasks) != 600:
        raise ValueError("Regional predictions are incomplete")
    values = []
    for prediction, task in zip(predictions, tasks, strict=True):
        truth = task["query_labels"]
        if (len(prediction) != 75 or len(truth) != 75 or
                any(type(x) is not int or x not in range(5) for x in prediction + truth)):
            raise ValueError("Invalid regional task labels/predictions")
        if any(prediction.count(c) != 15 or truth.count(c) != 15 for c in range(5)):
            raise ValueError("Regional balanced-capacity decision violated")
        values.append(sum(a == b for a, b in zip(prediction, truth)) / 75)
    return values


def check_stats(record, values):
    stats = summary(values)
    for name in ("accuracy", "ci95"):
        v = record.get(name)
        if type(v) not in (int, float) or not math.isfinite(v) or abs(v - stats[name]) > 1e-10:
            raise ValueError("Regional " + name + " differs from raw predictions")
    if record.get("episodes") != 600 or record.get("queries") != 45000 or record.get("correct") != sum(round(x * 75) for x in values):
        raise ValueError("Regional task/query counts disagree")
    for key, expected in (("ci95_low", stats["accuracy"] - stats["ci95"]), ("ci95_high", stats["accuracy"] + stats["ci95"])):
        if abs(record.get(key, float("inf")) - expected) > 1e-10:
            raise ValueError("Regional interval disagrees")


def check_pair(record, values, reference):
    actual = paired(values, reference)
    if any(abs(record.get(k, float("inf")) - v) > 1e-10 for k, v in actual.items()):
        raise ValueError("Regional paired comparison differs from predictions")


def ordered_tasks(rows, shot, split):
    tasks = sorted((r for r in rows if r["shots"] == shot), key=lambda r: r["episode"])
    if [r["episode"] for r in tasks] != list(range(600)):
        raise ValueError("Regional task identities are incomplete or duplicated")
    for task in tasks:
        support, query, truth = task["support_ids"], task["query_ids"], task["query_labels"]
        if len(support) != 5 * shot or len(query) != 75 or len(set(support + query)) != len(support) + 75:
            raise ValueError("Regional support/query images overlap")
        if any(not isinstance(i, str) or not i.startswith(split + "/") for i in support + query):
            raise ValueError("Regional task belongs to wrong split")
        classes = list(dict.fromkeys(i.split("/")[1] for i in support))
        if len(classes) != 5 or [sum(i.split("/")[1] == c for i in support) for c in classes] != [shot] * 5:
            raise ValueError("Regional support budget invalid")
        if (len(truth) != 75 or any(type(y) is not int or y not in range(5) for y in truth)
                or any(classes[y] != i.split("/")[1] for y, i in zip(truth, query))):
            raise ValueError("Regional task class/label mismatch")
    return tasks


def observed(core):
    regional = core.parent / "lab04_gpu_regional"
    paths = [regional / name for name in FILES]
    paths += [core / name for name in REFERENCES]
    paths += [Path(__file__).with_name(name) for name in SOURCES]
    rows = []
    for path in paths:
        if path.is_symlink() or not path.is_file():
            raise ValueError("Missing or unsafe regional evidence: " + path.name)
        stat = path.stat()
        rows.append((str(path), stat.st_size, stat.st_mtime_ns))
    return tuple(rows)


@lru_cache(maxsize=2)
def _audit_cached(core_path, observation):
    import numpy as np
    core = Path(core_path)
    directory = core.parent / "lab04_gpu_regional"
    result, plan, lock = (read(directory / name) for name in ("results.json", "plan.json", "validation_lock.json"))
    if result.get("track") != "regional" or plan.get("track") != "regional" or result.get("external_pretraining") is not False or plan.get("external_pretraining") is not False:
        raise ValueError("Regional release lineage mismatch")
    expected_files = set(FILES) - {"results.json"}
    if set(result.get("files", {})) != expected_files:
        raise ValueError("Regional evidence file allowlist changed")
    file_hashes = {}
    for name, expected in result["files"].items():
        actual = digest(directory / name)
        if actual != expected:
            raise ValueError("Regional file checksum mismatch: " + name)
        file_hashes[name] = actual
    if lock.get("plan_sha256") != file_hashes["plan.json"]:
        raise ValueError("Regional selection plan differs")
    if set(lock["inference_files"]) != {"medium.pt", "spatial_metric.pt", "base_transform.npz"}:
        raise ValueError("Regional inference assets invalid")
    for name, expected in {**lock["inference_files"], **lock["validation_files"]}.items():
        if file_hashes.get(name) != expected:
            raise ValueError("Regional selection hash disagrees")
    if set(plan["source_sha256"]) != set(SOURCES):
        raise ValueError("Regional source list changed")
    for name, expected in plan["source_sha256"].items():
        if digest(Path(__file__).with_name(name)) != expected:
            raise ValueError("Frozen regional implementation changed: " + name)
    for name, expected in plan["episode_files"].items():
        if name not in REFERENCES or digest(core / name) != expected:
            raise ValueError("Regional task list changed")
    if digest(core / "dataset_manifest.json") != plan["dataset_manifest_sha256"]:
        raise ValueError("Regional dataset identity changed")
    if (lock["views"] != plan["views"] or lock["selected"] != plan["selected"] or
            lock["kernel"] != plan["kernel"] or lock["kernel"] != {"weight": .2, "temperature": .2, "grid": 3}):
        raise ValueError("Regional inference configuration disagrees with selection")
    if lock["views"] != {"1": ["center", 0.], "5": ["corners", 0.]} or lock["selected"] != {"1": "best", "5": "average"}:
        raise ValueError("Unsupported regional web configuration")
    val_rows = [json.loads(line) for line in (core / "continued_validation_tasks.jsonl").read_text(encoding="utf-8").splitlines() if line]
    test_rows = read(core / "continued_episodes.json")["episodes"]
    base_rows = read(core / "episodes.json")["episodes"]
    val_tasks = {str(s): ordered_tasks(val_rows, s, "val") for s in (1, 5)}
    test_tasks = {str(s): ordered_tasks(test_rows, s, "test") for s in (1, 5)}
    base_tasks = {str(s): ordered_tasks(base_rows, s, "test") for s in (1, 5)}
    candidates = plan["candidates_in_tie_order"]
    if candidates != ["augmented", "rotation_views", "regional", "augmented_kernel", "regional_kernel"]:
        raise ValueError("Regional candidate search changed")
    val_scores = {}
    for name in candidates:
        with np.load(directory / f"val_{name}.npz", allow_pickle=False) as values:
            if set(values.files) != {"1", "5"}:
                raise ValueError("Incomplete validation predictions")
            val_scores[name] = {s: checked_predictions(values[s].tolist(), val_tasks[s]) for s in ("1", "5")}
        for shot in ("1", "5"):
            check_stats(lock["candidates"][name][shot], val_scores[name][shot])
            check_pair(lock["candidates"][name][shot]["paired_vs_augmented"], val_scores[name][shot], val_scores["augmented"][shot])
    winner = max(candidates, key=lambda name: sum(round(v * 75) for values in val_scores[name].values() for v in values))
    if lock["winner"] != winner or result["winner"] != winner or winner != "augmented_kernel":
        raise ValueError("Regional winner was not selected on the declared validation rule")
    predictions = read(directory / "test_predictions.json")
    comparisons = []
    for shot in ("1", "5"):
        check_stats(result["val"][shot], val_scores[winner][shot])
        check_stats(lock["validation"][shot], val_scores[winner][shot])
        values = checked_predictions(predictions[shot], test_tasks[shot])
        check_stats(result["test"][shot], values)
        baseline = []
        continued = []
        for base, reference in zip(base_tasks[shot], test_tasks[shot], strict=True):
            for key in ("support_ids", "query_ids", "query_labels"):
                if base[key] != reference[key]:
                    raise ValueError("Regional/core task pairing differs")
            truth = base["query_labels"]
            bp = base["methods"]["baseline"]["predictions"]
            baseline.append(sum(a == b for a, b in zip(bp, truth, strict=True)) / 75)
            continued.append(sum(a == b for a, b in zip(reference["predictions"], truth, strict=True)) / 75)
        pair = paired(values, baseline)
        prior = paired(values, continued)
        comparisons.append({"method": "regional", "label": LABEL, "shot": int(shot), **summary(values),
                            "paired_delta": pair["mean"], "paired_ci95": pair["ci95"],
                            "paired_vs_continued": prior["mean"], "paired_vs_continued_ci95": prior["ci95"],
                            "transductive": True, "balanced_queries": True, "decision_rule": "balanced_capacity",
                            "timing_scope": "not_recorded"})
    if observed(core) != observation:
        raise ValueError("Regional evidence changed during audit")
    identity = {**file_hashes, "results.json": digest(directory / "results.json"),
                "core_episodes": digest(core / "episodes.json"), **plan["episode_files"], **plan["source_sha256"]}
    revision = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    return {"verified": True, "artifact_revision": revision, "rows": comparisons,
            "checkpoint_sha256": file_hashes["medium.pt"], "config": {"views": lock["views"], "rules": lock["selected"], "kernel": lock["kernel"]},
            "model": {"name": "ResNet12-Regional", "widths": [32, 64, 128, 256], "parameters": 2494208,
                      "backbone_parameters": 2018048, "head_parameters": 476160},
            "winner": winner, "external_pretraining": False, "test_tasks": 1200, "validation_tasks": 6000,
            "scope": "单训练种子；公开测试任务已用于多轮对照；不同容量与训练预算，非原骨干校准消融。"}


def audit_regional(core_directory):
    core = Path(core_directory).resolve()
    if not (core.parent / "lab04_gpu_regional").exists():
        return None
    return deepcopy(_audit_cached(str(core), observed(core)))


def website_revision(core_revision, regional):
    if regional is None:
        return core_revision
    implementation = ":".join(digest(Path(__file__).with_name(name)) for name in ("regional_web.py", "regional_web_audit.py"))
    return hashlib.sha256(("lab04-web:" + core_revision + ":" + regional["artifact_revision"] + ":" + implementation).encode()).hexdigest()
