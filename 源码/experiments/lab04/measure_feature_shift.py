"""Descriptive base-to-novel feature probe. Frozen DA encoder; no fitting, decisions or accuracy."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .accuracy90_data import load_archive
from .data import digest_file
from .train_medium_gpu import medium_model
from .unified256_methods import descriptors, transform


def pooled_moments(means, variances, counts):
    """Population variance of a mixture includes the between-class component."""
    mu = np.average(means, axis=0, weights=counts)
    var = np.average(variances + np.square(means - mu), axis=0, weights=counts)
    return mu, var


def measure(data_root, outputs):
    artifacts = outputs / 'lab04'
    plan = json.loads((artifacts / 'dataset_manifest.json').read_bytes())['splits']
    names = {s: set(row['class_counts']) for s, row in plan.items()}
    assert all(names[a].isdisjoint(names[b]) for a, b in [('train', 'val'), ('train', 'test'), ('val', 'test')])
    for split, size in [('train', 64), ('val', 16), ('test', 20)]:
        assert len(names[split]) == size and list(plan[split]['class_counts'].values()) == [600] * size
    lock = json.loads(Path(__file__).with_name('live_assets.json').read_bytes())
    ids = ['lab04_unified256/da.pt', 'lab04_unified256/priors.npz']
    hashes = {name: digest_file(outputs / name) for name in ids}
    assert all(h == lock['assets'][k] for k, h in hashes.items())
    for name in ('train_medium_gpu.py', 'unified256_methods.py', 'models.py', 'accuracy90_data.py'):
        assert digest_file(Path(__file__).with_name(name)) == lock['sources'][name]
    novel = load_archive(data_root, artifacts, 'test')  # verifies original bytes, resolution and ID set
    assert sorted(np.bincount(novel.labels)) == [600] * 20
    torch.set_num_threads(2)
    encoder = medium_model().eval().to(memory_format=torch.channels_last)
    encoder.load_state_dict(torch.load(outputs / ids[0], map_location='cpu', weights_only=True))
    with np.load(outputs / ids[1], allow_pickle=False) as prior:
        center = prior['da_single_center'].copy()
        means, variances = [prior['da_single_' + name].astype('float64') for name in ('means', 'variances')]
    assert means.shape == variances.shape == (64, 256) and center.shape == (256,)
    raw = descriptors(encoder, novel.images, 'cpu')['single']
    z = transform(raw, {'center': torch.from_numpy(center)}).double().numpy()
    # Independent coordinates and population-moment checks, no class labels used in the feature transform.
    x = raw.double().numpy(); x = x / np.linalg.norm(x, axis=1, keepdims=True) - center
    np.testing.assert_allclose(z, x / np.linalg.norm(x, axis=1, keepdims=True), rtol=2e-5, atol=3e-7)
    weights = list(plan['train']['class_counts'].values())
    base_mu, base_var = pooled_moments(means, variances, weights)
    np.testing.assert_allclose(base_var, np.average(variances + means**2, axis=0, weights=weights) - base_mu**2, atol=1e-14)
    test_mu, test_var = z.mean(0), z.var(0, ddof=0)
    groups = [z[novel.labels == i] for i in range(20)]
    by_class = pooled_moments(np.stack([g.mean(0) for g in groups]), np.stack([g.var(0) for g in groups]), [len(g) for g in groups])
    np.testing.assert_allclose(by_class, (test_mu, test_var), atol=1e-14)
    return {'encoder': 'DA / ResNet12-256 / single view', 'metric_scope': 'base and novel class mixtures, not classification or a cross-domain experiment',
            'coordinates': 'L2-normalized GAP, subtract frozen base center, L2 normalize again', 'variance': 'population; base mixture includes within- and between-class terms',
            'base': {'classes': 64, 'images': sum(weights), 'source': 'saved training-only class moments'},
            'novel': {'classes': 20, 'images': len(z), 'source': 'complete verified mini-ImageNet test archive'}, 'dimensions': z.shape[1],
            'mean_gap_l2': float(np.linalg.norm(base_mu - test_mu)), 'variance_gap_rms': float(np.sqrt(np.mean((base_var - test_var)**2))),
            'assets_sha256': hashes, 'test_tar_sha256': plan['test']['archive']['sha256']}


def main():
    src = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root', type=Path, default=src / '.local/mini-imagenet')
    parser.add_argument('--outputs', type=Path, default=src / 'outputs')
    parser.add_argument('--json', type=Path, help='Optional measurement record (not a model input).')
    args = parser.parse_args(); result = measure(args.data_root, args.outputs)
    text = json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + '\n'
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True); args.json.write_text(text, encoding='utf-8')
    print(text, end='')


if __name__ == '__main__':
    main()
