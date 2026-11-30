"""Product APIs for verified 256-dimensional ResNet12 classifiers."""
from __future__ import annotations

import base64
import copy
import hashlib
import io
import json
import math
import threading
from pathlib import Path

from .lab_four import CLASS_NAMES
from .service import WebError

MODEL_NAME = "ResNet12＋局部匹配"
REFERENCE_OPTIONS = (
    ("full", "完整特征校准", "主模型", "均值与方差校准、原型自适应更新和查询均衡；作为校准消融的参照。"),
    ("baseline", "Baseline（普通ResNet12）", "主模型", "交叉熵监督训练，利用支持样本建立类别原型。"),
    ("maml", "MAML（元学习）", "主模型", "学习网络初始化，再用每个任务的支持样本适应模型。"),
    ("no_alignment", "校准：不使用分布对齐", "校准策略", "使用交叉熵训练的骨干，保留均值、方差校准及原型更新。"),
    ("no_mean", "校准：不使用均值校准", "校准策略", "保留方差校准、原型更新及查询均衡，不收缩支持集的特征均值。"),
    ("no_variance", "校准：不使用方差校准", "校准策略", "保留均值校准、原型更新及查询均衡，使用共享距离尺度。"),
    ("no_update", "校准：不更新原型", "校准策略", "使用支持样本完成均值方差校准，保留查询均衡，不迭代更新类别原型。"),
    ("no_balance", "校准：不使用查询均衡", "校准策略", "保留均值方差校准与原型更新，不引入查询类别数量均衡条件。"),
    ("full_flip", "双视图特征校准", "多视图与匹配", "融合原图与水平翻转的全局特征，再完成均值方差校准和原型更新。"),
    ("full_local", "特征校准＋局部匹配", "多视图与匹配", "以局部区域相似性辅助全局特征校准，使用单视图图像编码。"),
    ("full_flip_local", "双视图校准＋局部匹配", "多视图与匹配", "融合双视图全局描述与局部区域匹配，完成校准和原型更新。"),
    ("maml_no_adapt", "MAML：不进行任务适应", "元学习对照", "使用元训练后的初始化直接分类，不用支持样本更新网络参数。"),
)
METHODS = ("regional",) + tuple(option[0] for option in REFERENCE_OPTIONS)
DEFAULT_COMPARISON = ("regional", "baseline", "maml", "full")


ANALYSIS_PAIRS = (
    ("no_alignment", "full", "校准消融", "去除分布对齐"),
    ("no_mean", "full", "校准消融", "去除均值校准"),
    ("no_variance", "full", "校准消融", "去除方差校准"),
    ("no_update", "full", "校准消融", "去除原型更新"),
    ("no_balance", "full", "校准消融", "去除查询均衡"),
    ("full_flip", "full", "多视图与匹配", "加入双视图"),
    ("full_local", "full", "多视图与匹配", "加入局部匹配"),
    ("full_flip_local", "full", "多视图与匹配", "同时加入双视图与局部匹配"),
    ("full_flip_local", "full_flip", "逐项增益", "双视图基础上加入局部匹配"),
    ("full_flip_local", "full_local", "逐项增益", "局部匹配基础上加入双视图"),
    ("maml_no_adapt", "maml", "元学习对照", "去除支持集任务适应"),
)


def correct_count_distribution(counts, metric):
    """Histogram of real task correct counts; preserve the audited aggregate."""
    if len(counts) != 600 or any(type(c) is not int or not 0 <= c <= 75 for c in counts):
        raise ValueError("Invalid task correct counts")
    if sum(counts) != metric["correct"]:
        raise ValueError("Task distribution does not match audited metric")
    frequencies = [0] * 76
    for correct in counts:
        frequencies[correct] += 1
    return {"counts": frequencies, "tasks": len(counts), "queries_per_task": 75}


def comparison_analysis(references):
    """Orient audited paired statistics as variant minus its explicit reference."""
    from experiments.lab04.unified256_methods import METHODS as CONFIGS
    rows = []
    for method, reference, group, label in ANALYSIS_PAIRS:
        direct = method + "_minus_" + reference
        reverse = reference + "_minus_" + method
        sign = 1 if direct in references["paired"] else -1
        source = references["paired"][direct if sign == 1 else reverse]
        shots = {}
        for shot in ("1", "5"):
            value = source[shot]
            delta = sign * value["mean"]
            variant_metric = references["results"][method][shot]
            reference_metric = references["results"][reference][shot]
            if not math.isclose(delta, variant_metric["accuracy"] - reference_metric["accuracy"], abs_tol=1e-12):
                raise ValueError("Paired contrast does not match method metrics")
            if value["wins"] + value["ties"] + value["losses"] != 600:
                raise ValueError("Invalid paired task counts")
            shots[shot] = {
                "variant": copy.deepcopy(variant_metric), "reference": copy.deepcopy(reference_metric),
                "delta": delta, "ci95": value["ci95"],
                "ci95_low": delta - value["ci95"], "ci95_high": delta + value["ci95"],
                "wins": value["wins"] if sign == 1 else value["losses"],
                "ties": value["ties"], "losses": value["losses"] if sign == 1 else value["wins"],
            }
        rows.append({"id": method + "_vs_" + reference, "method": method, "reference_id": reference,
                     "group": group, "label": label, "shots": shots})
    configurations = []
    for method in ("full", "no_alignment", "no_mean", "no_variance", "no_update", "no_balance", "full_flip", "full_local", "full_flip_local"):
        spec = CONFIGS[method]
        configurations.append({"method": method, "alignment": spec.encoder == "da", "mean": spec.mean,
                               "variance": spec.variance, "update": spec.update, "balance": spec.balance,
                               "flip": spec.flip, "local": spec.local})
    return {
        "reference": {"id": "full", "name": "完整特征校准（单视图）",
                      "metrics": copy.deepcopy(references["results"]["full"])},
        "contrasts": rows, "configurations": configurations,
        "scope": "校准消融与多视图配置以完整特征校准为参照；元学习对照以MAML为参照。默认局部匹配模型的权重和决策流程独立，不作为这些消融的参照。",
    }


def validate_product_result(result, selected):
    """Validate the final exported record, not just its aggregate accuracy."""
    classes = result["classes"]
    ids = [c["id"] for c in classes]
    if len(ids) != 5 or len(set(ids)) != 5 or any(not isinstance(c["name"], str) or not c["name"] for c in classes):
        raise ValueError("Invalid class identities")
    support, queries = result["support"], result["queries"]
    samples = support + queries
    if len(support) != result["shots"] * 5 or len(queries) != 75 or len({s["id"] for s in samples}) != len(samples):
        raise ValueError("Duplicate or missing task images")
    for identifier in ids:
        if sum(s["class_id"] == identifier for s in support) != result["shots"] or sum(q["target_id"] == identifier for q in queries) != 15:
            raise ValueError("Invalid task class counts")
        if selected["decision_rule"] == "balanced_capacity" and sum(q["predicted_id"] == identifier for q in queries) != 15:
            raise ValueError("Invalid balanced assignment")
    for q in queries:
        if q["predicted_id"] not in ids or q["target_id"] not in ids or type(q["correct"]) is not bool or q["correct"] != (q["predicted_id"] == q["target_id"]):
            raise ValueError("Labels and correctness disagree")
        probabilities = q["probabilities"]
        if len(probabilities) != 5 or any(type(p) not in (float, int) or not math.isfinite(p) or not 0 <= p <= 1 for p in probabilities) or not math.isclose(sum(probabilities), 1., abs_tol=1e-5):
            raise ValueError("Invalid model scores")
        assigned = probabilities[ids.index(q["predicted_id"])]
        if not math.isclose(q["confidence"], assigned, abs_tol=1e-7):
            raise ValueError("Confidence differs from model score")
        if selected["decision_rule"] == "score_argmax" and assigned != max(probabilities):
            raise ValueError("Prediction differs from highest model score")
    if not math.isfinite(result["latency_ms"]) or result["latency_ms"] < 0 or result["correct"] != sum(q["correct"] for q in queries):
        raise ValueError("Invalid inference totals")
    return result


class ProductLabFourService:
    def __init__(self, artifacts: Path):
        self.artifacts = Path(artifacts).resolve()
        self._slot = threading.Lock()
        self._metadata_lock = threading.RLock()
        self._snapshot = None
        self._key = None
        self._thumbs = {}
        self._pool_hash = None
        self._references = None
        self._regional_revision = None
        self._reference_revision = None

    def regional_for_inference(self):
        from experiments.lab04.regional_web import _classifier
        from experiments.lab04.regional_web_audit import audit_regional
        audit = audit_regional(self.artifacts)
        return _classifier(str(self.artifacts.parent/'lab04_gpu_regional'),audit['artifact_revision']),audit['checkpoint_sha256']

    def references(self):
        if self._references is None:
            from .lab_four_unified import UnifiedLabFourService
            self._references = UnifiedLabFourService(self.artifacts)
        return self._references

    def snapshot(self):
        try:
            from experiments.lab04.artifact_audit import audit_publication
            from experiments.lab04.regional_web_audit import audit_regional, website_revision
            with self._metadata_lock:
                core = audit_publication(self.artifacts)
                regional = audit_regional(self.artifacts)
                if regional is None:
                    raise ValueError("Regional assets absent")
                references = self.references().snapshot()
                regional_revision = website_revision(core["artifact_revision"], regional)
                revision = hashlib.sha256((regional_revision + references["revision"] + json.dumps(("task-distributions-v1", REFERENCE_OPTIONS, ANALYSIS_PAIRS), ensure_ascii=False)).encode()).hexdigest()
                if self._key == revision:
                    return copy.deepcopy(self._snapshot)
                directory = self.artifacts.parent / "lab04_gpu_regional"
                result = json.loads((directory / "results.json").read_bytes())
                predictions = json.loads((directory / "test_predictions.json").read_bytes())
                tasks = json.loads((self.artifacts / "continued_episodes.json").read_bytes())["episodes"]
                metrics = {}
                distributions = {"regional": {}}
                for shot in (1, 5):
                    rows = sorted((r for r in tasks if r["shots"] == shot), key=lambda r: r["episode"])
                    counts = [sum(a == b for a, b in zip(pred, t["query_labels"], strict=True))
                              for pred, t in zip(predictions[str(shot)], rows, strict=True)]
                    item = result["test"][str(shot)]
                    audited = next(r for r in regional["rows"] if r["shot"] == shot)
                    if len(counts) != 600 or sum(counts) != item["correct"] or not math.isclose(audited["accuracy"], item["accuracy"], abs_tol=1e-12):
                        raise ValueError("Metric identity mismatch")
                    metrics[str(shot)] = {k: item[k] for k in ["accuracy", "ci95", "ci95_low", "ci95_high", "episodes", "queries", "correct"]}
                    distributions["regional"][str(shot)] = correct_count_distribution(counts, item)
                model = {
                    "name": MODEL_NAME, "architecture": "ResNet12", "embedding_dimensions": 256,
                    "channels": [32, 64, 128, 256], "parameters": regional["model"]["parameters"],
                    "backbone_parameters": regional["model"]["backbone_parameters"],
                    "spatial_parameters": regional["model"]["head_parameters"],
                    "checkpoint_sha256": regional["checkpoint_sha256"], "external_pretraining": False,
                }
                models = [{
                    **model, "id": "regional", "group": "主模型", "metrics": metrics,
                    "description": "结合多视图特征、局部匹配与原型更新，对整组查询图像联合分类。",
                    "training_note": "监督与空间特征训练；多视图编码和局部匹配。",
                    "runtime_note": "多视图图像分类在CPU上可能需要约一分钟。",
                    "transductive": True, "balanced_queries": True, "decision_rule": "balanced_capacity",
                }]
                lock = self.references()._lockdata
                from experiments.lab04 import unified256_methods as methods
                for identifier, name, group, description in REFERENCE_OPTIONS:
                    is_maml = identifier in methods.MAML_NAMES
                    spec = None if is_maml else methods.METHODS[identifier]
                    encoder = "maml" if is_maml else spec.encoder
                    parameter_count = references["model"]["maml_parameters" if is_maml else "parameters"]
                    training = ("监督骨干初始化后进行384个元训练任务；" + ("支持集任务适应。" if identifier == "maml" else "直接使用初始化分类。")) if is_maml else (
                        ("20轮交叉熵监督训练" if encoder == "ce" else "20轮交叉熵与分布对齐训练") +
                        ("；原图与水平翻转双视图。" if spec.flip else "；单视图编码。"))
                    models.append({
                        **model, "id": identifier, "name": name, "group": group, "description": description,
                        "parameters": parameter_count, "backbone_parameters": parameter_count, "spatial_parameters": 0,
                        "checkpoint_sha256": lock["files"][encoder + ".pt"],
                        "metrics": copy.deepcopy(references["results"][identifier]), "training_note": training,
                        "runtime_note": "CPU完成图像编码与分类；运行时间随任务和设备变化。",
                        "transductive": bool(spec and (spec.update or spec.balance)),
                        "balanced_queries": bool(spec and spec.balance), "decision_rule": "score_argmax",
                    })
                for identifier in [item[0] for item in REFERENCE_OPTIONS]:
                    distributions[identifier] = {}
                    for shot in ("1", "5"):
                        path = self.references().bundle / f"test_{identifier}_{shot}shot.jsonl"
                        rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
                        if sorted(row["episode"] for row in rows) != list(range(600)) or any(row["shots"] != int(shot) for row in rows):
                            raise ValueError("Invalid distribution task identity")
                        distributions[identifier][shot] = correct_count_distribution(
                            [row["correct"] for row in rows], references["results"][identifier][shot])
                self._snapshot = {
                    "available": True, "revision": revision, "default_method": "regional", "model": model,
                    "models": models, "default_comparison": list(DEFAULT_COMPARISON),
                    "analysis": comparison_analysis(references), "distributions": distributions,
                    "protocol": {"dataset": "mini-ImageNet", "train_classes": 64, "validation_classes": 16,
                                 "test_classes": 20, "image_size": 84, "ways": 5, "queries_per_class": 15,
                                 "tasks_per_shot": 600, "device": "CPU"},
                    "metrics": metrics,
                    "usage": {"query_balance": True, "transductive": True, "runtime_note": models[0]["runtime_note"]},
                    "comparison_note": "各方案使用相同类别划分与600个固定任务，骨干均输出256维特征。校准策略共用评测协议，训练权重和查询信息见方案说明；局部匹配默认模型具有独立训练与决策流程，结果用于系统性能比较。",
                }
                pool_hash = core["core"]["demo_pool"]["sha256"]
                if self._pool_hash != pool_hash:
                    self._thumbs.clear()
                self._pool_hash = pool_hash
                self._regional_revision = regional_revision
                self._reference_revision = references["revision"]
                self._key = revision
                return copy.deepcopy(self._snapshot)
        except (ImportError, OSError, ValueError, KeyError, TypeError, IndexError, RuntimeError) as exc:
            raise WebError("model_unavailable", "模型暂不可用，请检查本地模型文件和运行环境。", 503) from exc

    def thumbnail(self, index):
        if index not in self._thumbs:
            from PIL import Image
            from experiments.lab04.inference import load_demo_pool
            pool = load_demo_pool(self.artifacts)
            stream = io.BytesIO()
            Image.fromarray(pool["images"][index]).save(stream, format="JPEG", quality=88)
            self._thumbs[index] = "data:image/jpeg;base64," + base64.b64encode(stream.getvalue()).decode("ascii")
        return self._thumbs[index]

    def run(self, payload):
        shots = payload.get("shots", 5)
        seed = payload.get("seed", 20261124)
        method = payload.get("method", "regional")
        if (set(payload) - {"shots", "seed", "method"} or type(shots) is not int or shots not in (1, 5)
                or type(seed) is not int or not 0 <= seed <= 2147483647 or method not in METHODS):
            raise WebError("invalid_task", "请选择有效模型、每类1张或5张示例，并输入有效的任务编号。", 422)
        if not self._slot.acquire(blocking=False):
            raise WebError("busy", "分类正在运行，请稍后重试。", 429)
        try:
            snap = self.snapshot()
            selected = next(m for m in snap["models"] if m["id"] == method)
            if method == "regional":
                from experiments.lab04.regional_web import run_regional_episode
                raw = run_regional_episode(self.artifacts, shots=shots, seed=seed)
                if raw["artifact_revision"] != self._regional_revision or raw["pool_hash"] != self._pool_hash:
                    raise ValueError("Regional model or image pool identity mismatch")
                classes = [{"id": str(c["wnid"]), "name": CLASS_NAMES.get(c["name"].split(",")[0], c["name"])} for c in raw["classes"]]
                labels = {c["label"]: str(c["wnid"]) for c in raw["classes"]}
                support = [{"id": p["id"], "class_id": labels[p["label"]], "image": self.thumbnail(p["image_index"])} for p in raw["support"]]
                queries = [{"id": q["id"], "predicted_id": labels[q["prediction"]], "target_id": labels[q["label"]],
                            "correct": bool(q["correct"]), "confidence": q["confidence"],
                            "probabilities": q["probabilities"], "image": self.thumbnail(q["image_index"])} for q in raw["query"]]
                elapsed = raw["inference_ms"]
            else:
                import torch
                from experiments.lab04.inference import _INFERENCE_LOCK
                with _INFERENCE_LOCK:
                    torch.set_num_threads(2)
                    raw = self.references().run({"method": method, "shots": shots, "seed": seed})
                if raw["revision"] != self._reference_revision:
                    raise ValueError("Reference model identity mismatch")
                classes = raw["classes"]
                support = raw["support"]
                queries = [{**q, "probabilities": scores, "confidence": scores[predicted]}
                           for q, scores, predicted in zip(raw["queries"], raw["scores"], raw["predictions"], strict=True)]
                elapsed = raw["latency_ms"]
            if raw["checkpoint_sha256"] != selected["checkpoint_sha256"] or self.snapshot()["revision"] != snap["revision"]:
                raise ValueError("Model identity changed")
            for q in queries:
                probabilities = q["probabilities"]
                if len(probabilities) != 5 or any(not math.isfinite(v) or not 0 <= v <= 1 for v in probabilities) or not math.isclose(sum(probabilities), 1., abs_tol=1e-5):
                    raise ValueError("Invalid model scores")
            correct = sum(q["correct"] for q in queries)
            if len(support) != 5 * shots or len(queries) != 75 or not math.isclose(correct / 75, raw["accuracy"], abs_tol=1e-12):
                raise ValueError("Invalid task result")
            return validate_product_result({
                **({"calibration_trace": raw["calibration_trace"]} if method == "full" and "calibration_trace" in raw else {}),
                "model": selected["name"], "method": method, "compute": "live", "revision": snap["revision"],
                "checkpoint_sha256": raw["checkpoint_sha256"], "shots": shots, "seed": seed, "ways": 5,
                "correct": correct, "total": 75, "accuracy": correct / 75, "latency_ms": elapsed,
                "classes": classes, "support": support, "queries": queries,
                "decision_rule": selected["decision_rule"], "transductive": selected["transductive"],
                "balanced_queries": selected["balanced_queries"],
            }, selected)
        except WebError:
            raise
        except (ImportError, OSError, ValueError, KeyError, RuntimeError) as exc:
            raise WebError("classification_failed", "分类未完成，请检查模型文件后重试。", 503) from exc
        finally:
            self._slot.release()
