"""Evaluate frozen EuroSAT border prompts using the original training protocol.

Choose one shot budget per invocation. Smoke and verify use validation data.
Test evaluates the four prompt strategies and the fixed no-prompt baseline.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import platform
import statistics
import sys
from pathlib import Path

os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))

import torch
from PIL import Image
from torch.utils.data import DataLoader
from torch.nn import functional as F
from p25.data import Images, TEMPLATES, digest, import_team_eurosat
from p25.methods import text_weights
from p25.pixel_prompt import PixelBorderPrompt

RESOLUTIONS = (16, 24, 32, 64)
SELECTION = (16, 32, 64)
METHODS = {
    'Single 16': ('single', 16),
    'Single 32': ('single', 32),
    'Single 64': ('single', 64),
    'Multi-resolution': ('multi', None),
}
SEEDS = (1, 2, 3)
SHOT_BUDGETS = (1, 2, 4, 8, 16)


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def args_parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--mode', choices=('smoke', 'verify', 'test'), default='smoke')
    p.add_argument('--shots', type=int, choices=SHOT_BUDGETS, default=16)
    p.add_argument('--batch-size', type=int, default=8)
    p.add_argument('--data-root', type=Path, default=ROOT / 'data')
    p.add_argument('--eurosat-manifests', type=Path, default=ROOT / 'data' / 'manifests')
    p.add_argument('--clip-cache', type=Path, default=Path(os.environ.get('P25_CLIP_CACHE') or ROOT / '.cache' / 'clip'))
    p.add_argument('--development-root', type=Path, default=ROOT / 'results' / 'resolution_prompt_dev')
    p.add_argument('--output-root', type=Path, help='New output directory (default: results/resolution_prompt_final/k<shots>)')
    args = p.parse_args()
    require(args.batch_size > 0, 'Batch size must be positive')
    if args.output_root is None:
        args.output_root = ROOT / 'results' / 'resolution_prompt_final' / f'k{args.shots}'
    return args


def transform_at(preprocess, resolution):
    # Identical effective resize to train_resolution_prompts.py, extended to 24.
    return lambda image: preprocess(image.resize((resolution, resolution), resample=Image.Resampling.BICUBIC))


def load_manifest(args, seed):
    return import_team_eurosat(args.data_root, args.eurosat_manifests, args.shots, seed)


def discover_runs(root, shots):
    """Locate one full validation run per strategy and seed for this budget."""
    runs = {}
    for source in sorted(root.glob(f'k{shots}_s*_*/training.json')):
        training = json.loads(source.read_text(encoding='utf-8'))
        config = training['config']
        if config['max_steps'] or config['val_per_class']:
            continue
        require(config['shots'] == shots, f'Shot budget mismatch: {source}')
        strategy = (config['mode'], config['train_resolution'])
        method = next((name for name, setting in METHODS.items() if setting == strategy), None)
        key = method, config['seed']
        require(method is not None and config['seed'] in SEEDS, f'Unexpected run: {source}')
        require(key not in runs, f'Duplicate run for {key}: {source}. Use a root with one full run per strategy and seed.')
        runs[key] = source, training
    missing = [f'{method}, seed {seed}' for method in METHODS for seed in SEEDS
               if (method, seed) not in runs]
    require(not missing, f'Missing {shots}-shot runs under {root}: ' + '; '.join(missing))
    return runs


def prepare_run(source, training, manifest, device):
    path = source.with_name('best_prompt.pt')
    require(path.is_file(), f'Missing checkpoint: {path}')
    config = training['config']
    require(training['status'] == 'development_validation_only', f'Unexpected training status: {source}')
    require(config['dataset'] == 'eurosat', f'Dataset mismatch: {source}')
    require(config['validation_labels_evaluated'] == len(manifest['val']), f'Incomplete validation: {source}')
    train_resolutions = list(SELECTION) if config['mode'] == 'multi' else [config['train_resolution']]
    require(config['train_resolution_choices'] == train_resolutions, f'Training resolutions mismatch: {source}')
    require(config['epochs'] == 5 and config['batch_size'] == 2 and config['val_batch_size'] == 8
            and config['lr'] == 0.01 and config['optimizer'] == 'AdamW(weight_decay=0)'
            and config['border_width'] == 8 and config['max_delta'] == 0.25
            and training['optimizer_steps'] == 25 * config['shots'],
            f'Training settings differ from the final-report protocol: {source}')
    saved = torch.load(path, map_location='cpu', weights_only=True)
    require(saved['config'] == config, f'Checkpoint/training config mismatch: {path}')
    require(config['pool_sha256'] == manifest['pool_sha256'], f'Pool hash mismatch: {path}')
    require(config['manifest_sha256'] == digest(manifest), f'Manifest hash mismatch: {path}')
    require(config['template'] == TEMPLATES['eurosat'], f'Text template mismatch: {path}')
    require(config['precision'] == 'fp32' and config['model'] == 'OpenAI CLIP ViT-B/32', f'Model/precision mismatch: {path}')
    require(config['selection_resolutions'] == list(SELECTION), f'Selection resolutions mismatch: {path}')
    require(config['test_partition_evaluated'] is False and config['unseen_resolution_24_used'] is False, f'Unexpected selection history: {path}')
    require(saved['best_epoch'] == training['best_epoch'], f'Best epoch mismatch: {path}')
    require(math.isclose(saved['best_selection_score'], training['best_selection_score'], abs_tol=1e-5, rel_tol=0), f'Selection score mismatch: {path}')
    prompt = PixelBorderPrompt(image_size=224, border_width=config['border_width'], max_delta=config['max_delta'])
    prompt.load_state_dict(saved['state_dict'], strict=True)
    prompt.to(device).eval().requires_grad_(False)
    return prompt, path


@torch.no_grad()
def evaluate(model, prompt, text, rows, classes, preprocess, resolution, args, device, csv_path=None):
    loader = DataLoader(Images(rows, args.data_root, transform_at(preprocess, resolution)),
                        batch_size=args.batch_size, shuffle=False, num_workers=0)
    correct = count = 0
    handle = None
    try:
        if csv_path is not None:
            handle = csv_path.open('x', newline='', encoding='utf-8')
            writer = csv.writer(handle)
            writer.writerow(['row_index', 'image_id', 'manifest_row_json', 'true_label', 'predicted_label', 'true_class', 'predicted_class', 'confidence'])
        for images, labels in loader:
            images = images.to(device)
            if prompt is not None:
                images = prompt(images)
            features = F.normalize(model.encode_image(images).float(), dim=-1)
            logits = model.logit_scale.exp().detach() * (features @ text.T)
            require(torch.isfinite(logits).all().item(), 'Nonfinite logits')
            predictions = logits.argmax(-1).cpu()
            labels = labels.cpu()
            correct += (predictions == labels).sum().item()
            if handle is not None:
                confidence = logits.softmax(dim=-1).max(dim=-1).values.cpu().tolist()
                for j, (y, pred, conf) in enumerate(zip(labels.tolist(), predictions.tolist(), confidence)):
                    row = rows[count + j]
                    image_id = next((row[k] for k in ('path', 'relpath', 'relative_path', 'image_path', 'file', 'filename', 'id') if k in row), count + j)
                    writer.writerow([count+j, image_id, json.dumps(row, sort_keys=True), y, pred, classes[y], classes[pred], conf])
            count += len(labels)
    finally:
        if handle is not None:
            handle.close()
    require(count == len(rows) and count > 0, 'Evaluation sample count mismatch')
    return {'correct': correct, 'count': count, 'accuracy': 100.0 * correct / count}


def aggregate(records):
    by_method = {}
    for method in ('No Prompt', *METHODS):
        group = [r for r in records if r['method'] == method]
        per_seed = {}
        for r in group:
            scores = per_seed.setdefault(r['seed'], {})
            require(r['resolution'] not in scores, f'Duplicate score for {method}, seed {r["seed"]}')
            scores[r['resolution']] = r['accuracy']
        values = []
        for scores in per_seed.values():
            require(set(scores) == set(RESOLUTIONS), 'Incomplete resolution scores')
            values.append({**{f'acc{r}': scores[r] for r in RESOLUTIONS},
                           'mean_seen': statistics.mean(scores[r] for r in SELECTION),
                           'mean_all': statistics.mean(scores[r] for r in RESOLUTIONS),
                           **{f'drop{r}': scores[64]-scores[r] for r in (16,24,32)}})
        expected_seeds = {None} if method == 'No Prompt' else set(SEEDS)
        require(set(per_seed) == expected_seeds, f'Unexpected seed coverage for {method}')
        by_method[method] = {key: {'mean': statistics.mean(v[key] for v in values),
                                   'sample_std': statistics.stdev(v[key] for v in values) if len(values)>1 else None}
                             for key in values[0]}
    return by_method


def main():
    args = args_parser()
    runs = discover_runs(args.development_root, args.shots)
    if args.mode == 'test':
        require(not args.output_root.exists(), f'Output directory already exists: {args.output_root}')
    manifests = {seed: load_manifest(args, seed) for seed in SEEDS}
    manifest = manifests[SEEDS[0]]
    for m in manifests.values():
        require(len(m['train']) == 10 * args.shots and len(m['val']) == 2700
                and len(m['test']) == 8100, 'Unexpected manifest sizes')
        require(m['classes'] == manifest['classes'] and m['val'] == manifest['val']
                and m['test'] == manifest['test'], 'Different class order or held-out rows across seeds')
        require(m['pool_sha256'] == manifest['pool_sha256'], 'Shared pool hash mismatch')
    require(torch.cuda.is_available(), 'CUDA is required for pixel-prompt evaluation')
    torch.manual_seed(1)
    torch.cuda.manual_seed_all(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    device = 'cuda'
    keys = list(runs) if args.mode == 'test' else [('Multi-resolution', SEEDS[0])]
    prepared = {}
    for key in keys:
        source, training = runs[key]
        prepared[key] = prepare_run(source, training, manifests[key[1]], device)
    import clip
    model, preprocess = clip.load('ViT-B/32', device=device, jit=False, download_root=str(args.clip_cache))
    model.float().eval().requires_grad_(False)
    text = text_weights(model, manifest['classes'], TEMPLATES['eurosat']).detach()
    print(f'GPU: {torch.cuda.get_device_name(0)}; PyTorch: {torch.__version__}; mode: {args.mode}', flush=True)
    if args.mode != 'test':
        key = keys[0]
        prompt, path = prepared[key]
        _, training = runs[key]
        print(f'Loaded: {path.name} from {path.parent.name}', flush=True)
        rows = manifest['val'][:32] if args.mode == 'smoke' else manifest['val']
        for r in ((16,) if args.mode == 'smoke' else SELECTION):
            result = evaluate(model, prompt, text, rows, manifest['classes'], preprocess, r, args, device)
            print(f'Validation {r}: {result["correct"]}/{result["count"]}, {result["accuracy"]:.6f}%', flush=True)
            if args.mode == 'verify':
                expected = training['best_validation_accuracy_by_resolution'][str(r)]
                require(math.isclose(result['accuracy'], expected, abs_tol=1e-5, rel_tol=0), f'Validation accuracy mismatch at {r}: {expected}')
        print('PASS: validation-only ' + args.mode + '; no test images or 24x24 evaluated.', flush=True)
        return
    args.output_root.mkdir(parents=True, exist_ok=False)
    metadata = {'shots': args.shots, 'script_sha256': sha256(Path(__file__)), 'pool_sha256': manifest['pool_sha256'],
                'manifest_sha256_by_seed': {str(s): digest(m) for s,m in manifests.items()}, 'classes': manifest['classes'], 'resolutions': RESOLUTIONS,
                'python': platform.python_version(), 'torch': str(torch.__version__), 'cuda': torch.version.cuda,
                'gpu': torch.cuda.get_device_name(0), 'batch_size': args.batch_size,
                'checkpoints': [
                    {'method': method, 'seed': seed, 'source': str(source.relative_to(args.development_root).as_posix()),
                     'training_sha256': sha256(source), 'sha256': sha256(prepared[method, seed][1])}
                    for (method, seed), (source, _) in runs.items()
                ]}
    (args.output_root / 'metadata.json').write_text(json.dumps(metadata, indent=2), encoding='utf-8')
    records = []
    cases = [('No Prompt', None, None)] + [(method, seed, prompt)
                                        for (method, seed), (prompt, _) in prepared.items()]
    expected_count = len(cases) * len(RESOLUTIONS)
    for method, seed, prompt in cases:
        for r in RESOLUTIONS:
            tag = method.lower().replace(' ', '_').replace('-', '_') + (f'_s{seed}' if seed is not None else '') + f'_r{r}'
            filename = f'{tag}.csv'
            result = evaluate(model, prompt, text, manifest['test'], manifest['classes'], preprocess, r, args, device, args.output_root / filename)
            records.append({'method': method, 'seed': seed, 'resolution': r, **result, 'predictions': filename})
            (args.output_root / 'per_run.json').write_text(json.dumps(records, indent=2), encoding='utf-8')
            print(f'{len(records)}/{expected_count} {tag}: {result["accuracy"]:.4f}%', flush=True)
    require(len(records) == expected_count, 'Incomplete evaluations')
    aggregated = aggregate(records)
    (args.output_root / 'summary.json').write_text(json.dumps(aggregated, indent=2), encoding='utf-8')
    with (args.output_root / 'summary.csv').open('x', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        metrics = list(aggregated['No Prompt'])
        writer.writerow(['method'] + [f'{metric}_{suffix}' for metric in metrics for suffix in ('mean','sample_std')])
        for method, metrics_data in aggregated.items():
            writer.writerow([method] + [metrics_data[m][s] for m in metrics for s in ('mean','sample_std')])
    print(f'PASS: complete held-out evaluation: {args.output_root}', flush=True)


if __name__ == '__main__':
    main()
