"""Real CPU inference for user supplied five-way support/query images."""
from __future__ import annotations
import base64
import hashlib
import io
import time
import warnings
import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError
import torch
from torch.nn import functional as F
from .service import WebError


def decode_image(value):
    try:
        prefix, encoded = value.split(',', 1)
        if prefix not in ('data:image/png;base64', 'data:image/jpeg;base64', 'data:image/webp;base64'):
            raise ValueError('Unsupported format')
        raw = base64.b64decode(encoded, validate=True)
        if len(raw) > 2 * 1024 * 1024:
            raise ValueError('Image too large')
        with warnings.catch_warnings():
            warnings.simplefilter('error', Image.DecompressionBombWarning)
            with Image.open(io.BytesIO(raw)) as source:
                if source.format not in ('PNG', 'JPEG', 'WEBP') or source.width * source.height > 16000000 or getattr(source, 'n_frames', 1) != 1:
                    raise ValueError('Unsupported image')
                source.load()
                image = ImageOps.exif_transpose(source).convert('RGB').resize((84, 84), Image.Resampling.BICUBIC)
                pixels = np.array(image, dtype=np.uint8)
        stream = io.BytesIO()
        Image.fromarray(pixels).save(stream, format='PNG')
        return pixels, 'data:image/png;base64,' + base64.b64encode(stream.getvalue()).decode(), hashlib.sha256(pixels.tobytes()).hexdigest()
    except (ValueError, OSError, UnidentifiedImageError, Image.DecompressionBombError, Image.DecompressionBombWarning) as exc:
        raise WebError('invalid_image', '图片无法读取。请上传静态PNG、JPEG或WebP，单张不超过2MB和1600万像素。', 422) from exc


def regional_predict(service, images, labels, shots, balanced):
    from experiments.lab04.regional_web import decision_scores
    from experiments.lab04.regional_kernel import collect_regions, kernel_features
    from experiments.lab04.multiscale_study import representation
    from experiments.lab04.prototype_restarts import smooth, initial_centers
    model, checkpoint = service.regional_for_inference()
    started = time.perf_counter()
    with torch.inference_mode():
        view = model.views[str(shots)]
        embedding = representation(model.extractor.collect(images, [view]), *view)
        patches = collect_regions(model.extractor.original.model, images, 'cpu', model.kernel['grid'])
        joint = kernel_features(torch.from_numpy(embedding)[None], torch.from_numpy(patches)[None], model.kernel)
        y = torch.as_tensor(labels)[None].long()
        s, q = joint[:, :len(labels)], joint[:, len(labels):]
        if balanced:
            pred, scores = decision_scores(s, y, q, model.rules[str(shots)])
        else:
            support, query = smooth(s, q)
            prior = 3 * (F.one_hot(y, 5).to(s.dtype).transpose(1, 2) @ support)
            centers = initial_centers(query, F.normalize(prior, dim=-1))
            for _ in range(12):
                logits = query[:, None] @ centers.transpose(-1, -2)
                w = (logits / .08).softmax(-1)
                centers = F.normalize(prior[:, None] + w.transpose(-1, -2) @ query[:, None], dim=-1)
            logits = query[:, None] @ centers.transpose(-1, -2)
            w = (logits / .08).softmax(-1)
            objective = (w * (logits - .08 * w.clamp_min(1e-12).log())).sum((-1, -2)) + (prior[:, None] * centers).sum((-1, -2))
            if model.rules[str(shots)] == 'best':
                probs = w[torch.arange(len(s)), objective.argmax(-1)]
            else:
                probs = ((objective / .35).softmax(-1)[:, :, None, None] * w).sum(1)
            scores = probs.cpu().numpy()
            pred = scores.argmax(-1)
    return {'predictions': pred[0].tolist(), 'scores': scores[0].tolist(), 'latency_ms': (time.perf_counter()-started)*1000,
            'checkpoint_sha256': checkpoint}


def unified_predict(service, images, labels, method, balanced):
    # Both input paths use the same feature extractor, scores and diagnostic taps.
    return service.references().predict(images, labels, method, balanced=balanced)


def run_upload(service, payload):
    if not service._slot.acquire(blocking=False):
        raise WebError('busy', '分类正在运行，请稍后重试。', 429)
    try:
        snap = service.snapshot()
        method, shots = payload['method'], payload['shots']
        selected = next(m for m in snap['models'] if m['id'] == method)
        pixels, support, queries, hashes, labels = [], [], [], [], []
        classes = [{'id': 'class-'+str(i), 'name': c['name'].strip()} for i, c in enumerate(payload['classes'])]
        for i, c in enumerate(payload['classes']):
            for img in c['support']:
                data, thumbnail, digest = decode_image(img['image'])
                pixels.append(data); hashes.append(digest); labels.append(i)
                support.append({'id': digest, 'class_id': classes[i]['id'], 'image': thumbnail, 'name': img['name']})
        for img in payload['queries']:
            data, thumbnail, digest = decode_image(img['image'])
            pixels.append(data); hashes.append(digest)
            queries.append({'id': digest, 'image': thumbnail, 'name': img['name']})
        if len(set(hashes)) != len(hashes):
            raise WebError('duplicate_images', '参考图片和待分类图片中存在重复图片，请移除重复项后再运行。', 422)
        balanced = payload['balanced']
        task_id = hashlib.sha256(repr((hashes, labels, [c['name'] for c in classes], balanced)).encode()).hexdigest()
        from experiments.lab04.inference import _INFERENCE_LOCK
        with _INFERENCE_LOCK:
            torch.set_num_threads(2)
            raw = regional_predict(service, np.stack(pixels), labels, shots, balanced) if method == 'regional' else unified_predict(service, np.stack(pixels), labels, method, balanced)
        if service.snapshot()['revision'] != snap['revision'] or raw['checkpoint_sha256'] != selected['checkpoint_sha256']:
            raise ValueError('Model changed during inference')
        if len(raw['predictions']) != len(queries) or len(raw['scores']) != len(queries):
            raise ValueError('Missing predictions')
        effective_balance = balanced and selected['balanced_queries']
        if method == 'full':
            from .lab_four_live import trace_ok
            if not trace_ok(raw.get('calibration_trace'), shots, len(queries), effective_balance):
                raise ValueError('Invalid calibration trace')
        hard_capacity = method == 'regional' and balanced
        if not np.isfinite(raw['latency_ms']) or raw['latency_ms'] < 0:
            raise ValueError('Invalid inference duration')
        if hard_capacity and any(raw['predictions'].count(i) != len(queries)//5 for i in range(5)):
            raise ValueError('Inconsistent balanced decisions')
        for query, pred, scores, source in zip(queries, raw['predictions'], raw['scores'], payload['queries'], strict=True):
            if len(scores) != 5 or not np.isfinite(scores).all() or min(scores) < 0 or max(scores) > 1 or not np.isclose(sum(scores), 1, atol=1e-5) or pred not in range(5):
                raise ValueError('Invalid probabilities')
            if type(pred) is not int or (not hard_capacity and scores[pred] < max(scores)):
                raise ValueError('Prediction does not match model decision rule')
            target = source['target']
            query.update(predicted_id=classes[pred]['id'], probabilities=scores, confidence=scores[pred],
                         target_id=classes[target]['id'] if target is not None else None,
                         correct=bool(pred == target) if target is not None else None)
        labeled = [q for q in queries if q['target_id'] is not None]
        correct = sum(q['correct'] for q in labeled)
        return {**({'calibration_trace': raw['calibration_trace']} if 'calibration_trace' in raw else {}),
                'model': selected['name'], 'method': method, 'compute': 'live', 'source': 'upload', 'task_id': task_id,
                'revision': snap['revision'], 'checkpoint_sha256': raw['checkpoint_sha256'], 'shots': shots,
                'classes': classes, 'support': support, 'queries': queries, 'total': len(queries), 'labeled_total': len(labeled),
                'correct': correct if labeled else None, 'accuracy': correct / len(labeled) if labeled else None,
                'latency_ms': raw['latency_ms'], 'balanced_queries': balanced and selected['balanced_queries'],
                'decision_rule': 'balanced_capacity' if method == 'regional' and balanced else 'score_argmax',
                'transductive': selected['transductive'] and (method != 'no_update' or effective_balance),
                'decision_note': ('本方案不使用查询类别均衡约束' if not selected['balanced_queries'] else
                                   '按每类查询数量相同进行联合推理' if balanced else
                                   '未假设查询类别数量相同，均衡软分配和硬容量约束已关闭')}
    except WebError:
        raise
    except (ValueError, OSError, KeyError, RuntimeError) as exc:
        raise WebError('classification_failed', '图片分类未完成，请检查输入和模型后重试。', 503) from exc
    finally:
        service._slot.release()
