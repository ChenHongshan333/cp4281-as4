"""Verify downloaded train/val run provenance before evaluating its weights.

Only locally available train/val shards are verified against the run hashes;
the report lists missing shards explicitly. No test files or training updates.
"""

import argparse
import hashlib
import json
from pathlib import Path
import zipfile

import numpy as np
import torch

from learned_sim.evaluation import sample_windows
from rigid_sim.paths import PROJECT_ROOT
from scripts.evaluate import sha256


def check(run_dir, data_root, source_archive=None, evaluation_dir=None):
    run_dir, data_root = Path(run_dir), Path(data_root)
    evaluation_dir = Path(evaluation_dir) if evaluation_dir is not None else run_dir / 'eval'
    run = json.loads((run_dir / 'run.json').read_text(encoding='utf-8'))
    summary = json.loads((run_dir / 'summary.json').read_text(encoding='utf-8'))
    score = json.loads((evaluation_dir / 'scores.json').read_text(encoding='utf-8'))
    records = [json.loads(line) for line in (run_dir / 'train_log.jsonl').read_text(encoding='utf-8').splitlines()]
    if summary['status'] != 'complete' or run['test_loaded'] or run['training_split'] != 'train' or run['validation_split'] != 'val':
        raise ValueError('Expected a complete train/val-only run.')
    if [r['step'] for r in records] != list(range(1, run['steps']+1)):
        raise ValueError('Training update log is incomplete or not contiguous.')
    if sha256(data_root / 'meta.json') != run['meta_sha256'] or score['meta_sha256'] != run['meta_sha256']:
        raise ValueError('Metadata hashes differ.')
    verified, missing = {}, {}
    for split in ('train', 'val'):
        expected = run['split_shard_sha256'][split]
        verified[split], missing[split] = {}, []
        for name, digest in expected.items():
            path = data_root / split / name
            if path.is_file():
                if sha256(path) != digest:
                    raise ValueError(f'Shard hash differs: {path}')
                verified[split][name] = digest
            else:
                missing[split].append(name)
        if any(p.name not in expected for p in (data_root / split).glob('shard_*.npz')):
            raise ValueError('Local dataset contains shards absent from the manifest.')
    if not verified['val'] or 'shard_00000.npz' not in verified['val']:
        raise ValueError('The first validation shard is required for prefix evaluation.')
    for group in (run['source_sha256'], score['source_sha256']):
        for name, digest in group.items():
            if sha256(PROJECT_ROOT / name) != digest:
                raise ValueError(f'Current source differs from the recorded run: {name}')
    if source_archive is not None:
        with zipfile.ZipFile(source_archive) as archive:
            for name, digest in run['source_sha256'].items():
                if hashlib.sha256(archive.read(name)).hexdigest() != digest:
                    raise ValueError(f'Source archive differs: {name}')
    stages = {}
    for stage, step in (('initial', None), ('best', summary['best_step']), ('latest', run['steps'])):
        path = run_dir / stage / 'model.pt'
        checkpoint = torch.load(path, map_location='cpu', weights_only=True)
        if checkpoint['config'] != run['model']:
            raise ValueError(f'{stage}: model config differs.')
        settings = {k: checkpoint.get(k, 0.0 if k.endswith('_m') else 'none') for k in run['inference_settings']}
        if settings != run['inference_settings']:
            raise ValueError(f'{stage}: saved correction settings differ.')
        if not all(torch.isfinite(t).all() for t in checkpoint['state_dict'].values()):
            raise ValueError(f'{stage}: nonfinite weights.')
        if sum(t.numel() for t in checkpoint['state_dict'].values()) != run['parameters']:
            raise ValueError(f'{stage}: parameter count differs.')
        if step is not None:
            training = checkpoint['training']
            if (training['optimizer_steps'] != step or training['split'] != 'train'
                    or training['meta_sha256'] != run['meta_sha256'] or training['seed'] != run['seed']
                    or training['episodes_used'] != run['train_episodes_used']
                    or training['train_through_correction'] != run['train_through_correction']):
                raise ValueError(f'{stage}: training provenance differs.')
        stages[stage] = {'step': step, 'sha256': sha256(path)}
    if stages['best']['sha256'] != score['weights_sha256']:
        raise ValueError('Downloaded best weights differ from the evaluated checkpoint.')
    windows = run['train_episodes_used'] * (300-run['history'])
    generator = torch.Generator().manual_seed(run['seed']+1)
    stream = hashlib.sha256()
    for _ in records:
        stream.update(torch.randint(windows, (run['batch_size'],), generator=generator).numpy().tobytes())
    if stream.hexdigest() != summary['training_window_indices_sha256']:
        raise ValueError('Reconstructed training-index stream differs.')
    with np.load(evaluation_dir / 'e1_windows.npz') as saved:
        pairs = saved['windows']
        if not np.array_equal(pairs, sample_windows(score['e1']['episodes_available'], score['e1']['windows'], score['seed'])):
            raise ValueError('Saved validation pairs differ from the declared sample.')
        pair_hash = hashlib.sha256(pairs.tobytes()).hexdigest()
    result = {'status': 'PASS', 'run_dir': str(run_dir.resolve()), 'data_root': str(data_root.resolve()),
              'evaluation_dir': str(evaluation_dir.resolve()),
              'host': run['host'], 'full_update_records': len(records), 'checkpoints': stages,
              'verified_local_shards': verified, 'unavailable_local_shards': missing,
              'source_hashes_match_current': True, 'source_archive_checked': source_archive is not None,
              'training_sample_stream_reconstructed': True, 'eval_pair_sha256': pair_hash,
              'test_files_opened': False,
              'note': 'Only available local shards are hash-verified. Full remote data counts are recorded in run.json.'}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', required=True, type=Path)
    parser.add_argument('--data-root', required=True, type=Path)
    parser.add_argument('--source-archive', type=Path)
    parser.add_argument('--evaluation-dir', type=Path, help='Evaluation location when it is outside the train run directory.')
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    if args.output.exists() or args.output.resolve().is_relative_to(args.data_root.resolve()):
        parser.error('Use a fresh report file outside the dataset.')
    torch.set_num_threads(1)
    result = check(args.run_dir, args.data_root, args.source_archive, args.evaluation_dir)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2)+'\n', encoding='utf-8')
    print(json.dumps({'status': result['status'], 'host': result['host'],
                      'full_update_records': result['full_update_records'], 'checkpoints': result['checkpoints'],
                      'locally_verified_shards': {k: len(v) for k, v in result['verified_local_shards'].items()}}, indent=2))


if __name__ == '__main__':
    main()
