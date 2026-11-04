"""Train the first reference simulator; defaults are a bounded smoke run.

Use only existing data from our Part 1 generator. Training samples train windows
with replacement; validation uses fixed true-history val windows. Test is never
loaded. There is no resume support yet; every run requires a fresh output path.
"""

import argparse
from dataclasses import asdict
import hashlib
import json
import math
from pathlib import Path
import platform
import time

import numpy as np
import torch

from learned_sim.evaluation import evaluate_one_frame, evaluate_rollout
from learned_sim.model import ModelConfig, PoseMLP, save_checkpoint
from learned_sim.predict import Simulator
from learned_sim.training import SceneFeatureCache, particle_mse
from learned_sim.training import predict_for_loss
from learned_sim.training_inventory import inspect_training_splits
from learned_sim.training_control import ValidationCheckpoints, learning_rate
from rigid_sim.paths import PROJECT_ROOT
from rigid_sim.rigid_data import RigidBodyDataset, collate


def digest(path):
    value = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b''):
            value.update(chunk)
    return value.hexdigest()


def run(args):
    if args.output.exists():
        raise ValueError(f'Output already exists; use a fresh run directory: {args.output}')
    if args.output.resolve().is_relative_to(args.root.resolve()):
        raise ValueError('Training output must be outside the dataset.')
    if (args.steps < 1 or args.batch_size < 1 or args.batch_size > 256
            or args.validate_every < 1 or args.log_every < 1 or args.val_windows < 1
            or args.val_episodes < 1 or args.rollout_episodes < 1
            or args.rollout_every < 0
            or not math.isfinite(args.lr) or args.lr <= 0):
        raise ValueError('Use positive steps, intervals, validation counts, lr, and batch size 1..256.')
    if args.max_train_episodes is not None and args.max_train_episodes < 1:
        raise ValueError('max-train-episodes must be positive.')
    if not math.isfinite(args.attachment_tolerance_mm) or args.attachment_tolerance_mm < 0:
        raise ValueError('Attachment tolerance must be finite and nonnegative.')
    if (args.position_correction == 'none'
            and (args.train_through_correction or args.attachment_tolerance_mm != 0)):
        raise ValueError('Training through correction or positive tolerance requires attachment correction.')
    inference_settings = {'position_correction': args.position_correction,
                          'attachment_tolerance_m': args.attachment_tolerance_mm / 1000}
    if args.purpose == 'smoke' and (args.steps > 1000 or (args.max_train_episodes or 1000) > 5000):
        raise ValueError('Smoke runs are limited to 1000 steps and 5000 train episodes.')
    if args.purpose == 'pilot' and (args.steps > 5000 or args.max_train_episodes is not None):
        raise ValueError('Pilot runs use the complete train split, with at most 5000 updates.')
    if args.rollout_every and args.rollout_every % args.validate_every != 0:
        raise ValueError('rollout-every must be a multiple of validate-every, or zero to disable.')
    lr_config = {'schedule': args.lr_schedule, 'minimum': args.min_lr, 'decay_start': args.lr_decay_start}
    learning_rate(1, args.steps, args.lr, **lr_config)  # Validate before opening data/creating output.
    started = time.perf_counter()
    meta_path = args.root / 'meta.json'
    meta = json.loads(meta_path.read_text(encoding='utf-8'))
    if (meta.get('status') != 'complete' or meta.get('simulation', {}).get('binding') != 'pyb2d3'
            or meta.get('simulation', {}).get('frames') != 300 or meta.get('simulation', {}).get('fps') != 60):
        raise ValueError('Expected a completed dataset from our Part 1 generator.')
    if args.purpose in ('train', 'pilot') and (meta.get('purpose') != 'dataset'
            or meta.get('generated_counts') != {'train': 90000, 'val': 5000, 'test': 5000}):
        raise ValueError('Formal training requires the completed 90k/5k/5k dataset.')
    inventory = inspect_training_splits(args.root, meta.get('generated_counts', {}),
                                        require_complete=args.purpose in ('train', 'pilot'))
    print(json.dumps({'training_inventory': inventory}), flush=True)
    device = torch.device(args.device)
    if device.type == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA was requested but is unavailable; no CPU fallback was used.')
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    print('Loading assignment train/val datasets; the reader eagerly loads each full split.', flush=True)
    data_started = time.perf_counter()
    train = RigidBodyDataset(args.root, 'train', history=Simulator.history)
    val = RigidBodyDataset(args.root, 'val', history=Simulator.history)
    data_loading_seconds = time.perf_counter() - data_started
    if any(len(dataset.episodes) != inventory['splits'][split]['episodes']
           for split, dataset in (('train', train), ('val', val))):
        raise ValueError('Loaded episode counts differ from the preflight inventory.')
    loaded_train = len(train.episodes)
    limit = args.max_train_episodes
    if limit is None and args.purpose == 'smoke':
        limit = min(1000, loaded_train)
    if limit is not None:
        if limit > loaded_train:
            raise ValueError('Train episode limit exceeds the available split.')
        train.episodes = train.episodes[:limit]
    if args.val_episodes > len(val.episodes) or args.rollout_episodes > args.val_episodes:
        raise ValueError('Validation/rollout limits must fit the available validation episodes.')
    val_limit = args.val_episodes
    config = ModelConfig(contact_mode=args.contact_mode)
    model = PoseMLP(config).to(device)
    # Start at the constant-motion/gravity base, so random corrections cannot
    # dwarf the millimetre next-frame errors. Corrections are learned from train.
    torch.nn.init.zeros_(model.network[-1].weight)
    torch.nn.init.zeros_(model.network[-1].bias)
    initial_parameter_digest = hashlib.sha256()
    for name, value in model.state_dict().items():
        array = value.detach().cpu().numpy()
        initial_parameter_digest.update(name.encode('utf-8'))
        initial_parameter_digest.update(str((array.dtype.str, array.shape)).encode('utf-8'))
        initial_parameter_digest.update(array.tobytes())
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-6)
    generator = torch.Generator().manual_seed(args.seed + 1)
    sampled_index_digest = hashlib.sha256()
    cache = SceneFeatureCache()
    source_paths = ('scripts/train.py', 'scripts/lr_ablation.py', 'cluster/train_smoke.sbatch',
                    'cluster/train_pilot.sbatch', 'cluster/train_lr_comparison.sbatch',
                    'learned_sim/training.py', 'learned_sim/model.py', 'learned_sim/contact_features.py',
                    'learned_sim/attachments.py',
                    'learned_sim/training_inventory.py',
                    'learned_sim/training_control.py',
                    'learned_sim/predict.py', 'learned_sim/evaluation.py', 'learned_sim/metrics.py',
                    'rigid_sim/rigid_data.py', 'rigid_sim/particles.py', 'rigid_sim/parameters.py')
    manifest = {
        'purpose': args.purpose, 'seed': args.seed, 'history': model.config.history,
        'root': str(args.root.resolve()), 'training_split': 'train', 'validation_split': 'val',
        'train_episodes_loaded': loaded_train, 'train_episodes_used': len(train.episodes),
        'val_episodes_used': val_limit, 'test_loaded': False,
        'steps': args.steps, 'batch_size': args.batch_size, 'lr': args.lr,
        'lr_schedule': args.lr_schedule, 'min_lr': args.lr/10 if args.min_lr is None else args.min_lr,
        'lr_decay_start': args.lr_decay_start,
        'validate_every': args.validate_every, 'val_windows': args.val_windows,
        'rollout_every': args.rollout_every, 'rollout_episodes': args.rollout_episodes,
        'data_loading_seconds': data_loading_seconds, 'training_inventory': inventory,
        'sampling': 'uniform train windows with replacement; prefix episode limit for smoke runs',
        'loss': 'equal-body/equal-scene particle mean squared distance / (0.01 m)^2',
        'optimizer': 'AdamW, weight_decay=1e-6, gradient norm clip=1',
        'model': asdict(model.config), 'device': str(device), 'host': platform.node(),
        'parameters': sum(p.numel() for p in model.parameters()),
        'initial_parameters_sha256': initial_parameter_digest.hexdigest(),
        'train_through_correction': args.train_through_correction,
        'inference_settings': inference_settings,
        'training_output': 'corrected' if args.train_through_correction else 'raw',
        'python': platform.python_version(), 'torch': str(torch.__version__), 'numpy': np.__version__,
        'meta_sha256': digest(meta_path),
        'split_shard_sha256': {split: {p.name: digest(p) for p in sorted((args.root / split).glob('shard_*.npz'))}
                               for split in ('train', 'val')},
        'source_sha256': {p: digest(PROJECT_ROOT / p) for p in source_paths},
        'note': 'Training/validation records; not final test scores or final model certification.'}
    if device.type == 'cuda':
        torch.cuda.reset_peak_memory_stats(device)
        properties = torch.cuda.get_device_properties(device)
        manifest.update(gpu=properties.name, gpu_capacity_gib=properties.total_memory / 1024**3)
    args.output.mkdir(parents=True, exist_ok=False)
    checkpoints = ValidationCheckpoints(args.output, inference_settings)
    (args.output / 'run.json').write_text(json.dumps(manifest, indent=2) + '\n', encoding='utf-8')
    save_checkpoint(model, args.output / 'initial', **inference_settings)
    validation_started = time.perf_counter()
    initial, _ = evaluate_one_frame(Simulator(str(args.output / 'initial'), str(device)), val,
                                    windows=args.val_windows, seed=args.seed, batch_size=args.batch_size,
                                    max_episodes=val_limit)
    validation_seconds = time.perf_counter() - validation_started
    update_seconds = 0.0
    val_rollout = None

    def rollout_data():
        nonlocal val_rollout
        if val_rollout is None:
            val_rollout = RigidBodyDataset(args.root, 'val', history=Simulator.history, mode='episode', start=10)
        return val_rollout

    print(f'Initial val E1={initial["e1"]:.6f}; training {args.steps} steps on {len(train.episodes)} episodes.', flush=True)
    best_e1, best_step = float('inf'), None
    records = []
    log_path = args.output / 'train_log.jsonl'
    with log_path.open('w', encoding='utf-8') as handle:
        for step in range(1, args.steps + 1):
            update_started = time.perf_counter()
            current_lr = learning_rate(step, args.steps, args.lr, **lr_config)
            for group in optimizer.param_groups:
                group['lr'] = current_lr
            sampled_indices = torch.randint(len(train), (args.batch_size,), generator=generator)
            sampled_index_digest.update(sampled_indices.numpy().tobytes())
            indices = sampled_indices.tolist()
            batch = collate([train[i] for i in indices])
            features, moments = cache.batch(batch['episode'], batch['scenes'], device)
            history, target = batch['history'].to(device), batch['target'][:, :, 0].to(device)
            mask = batch['mask'].to(device)
            model.train()
            optimizer.zero_grad(set_to_none=True)
            prediction = predict_for_loss(model, history, mask, features, batch['scenes'],
                                          attachment_tolerance_m=(inference_settings['attachment_tolerance_m']
                                                                   if args.train_through_correction else None))
            mse_m2 = particle_mse(prediction, target, mask, moments)
            loss = mse_m2 / .01**2
            if not torch.isfinite(loss):
                raise RuntimeError(f'Non-finite training loss at step {step}.')
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
            optimizer.step()
            record = {'step': step, 'loss_cm2': loss.item(),
                      'particle_rms_mm': mse_m2.detach().sqrt().item() * 1000, 'learning_rate': current_lr}
            # The scalar transfers above wait for the CUDA work in this update.
            duration = time.perf_counter() - update_started
            update_seconds += duration
            record.update(update_seconds=duration, training_update_seconds=update_seconds,
                          updates_per_second=step/update_seconds,
                          sampled_windows_per_second=step*args.batch_size/update_seconds,
                          cached_train_scenes=len(cache.values))
            if step % args.validate_every == 0 or step == args.steps:
                provenance = {'root': str(args.root.resolve()), 'meta_sha256': manifest['meta_sha256'],
                              'split': 'train', 'seed': args.seed, 'optimizer_steps': step,
                              'purpose': args.purpose, 'episodes_used': len(train.episodes)}
                provenance.update(train_through_correction=args.train_through_correction,
                                  inference_settings=inference_settings, learning_rate=current_lr,
                                  lr_schedule=args.lr_schedule)
                snapshot = checkpoints.snapshot(model, step, provenance)
                validation_started = time.perf_counter()
                validation, _ = evaluate_one_frame(Simulator(str(snapshot.parent), str(device)), val,
                                                   windows=args.val_windows, seed=args.seed,
                                                   batch_size=args.batch_size, max_episodes=val_limit)
                validation_seconds += time.perf_counter() - validation_started
                record['val_e1'] = validation['e1']
                if validation['e1'] < best_e1:
                    best_e1, best_step = validation['e1'], step
                if args.rollout_every and step % args.rollout_every == 0:
                    rollout_started = time.perf_counter()
                    try:
                        current, _ = evaluate_rollout(Simulator(str(snapshot.parent), str(device)),
                                                      rollout_data(), batch_size=min(args.batch_size, args.rollout_episodes),
                                                      max_episodes=args.rollout_episodes)
                        record.update(val_er_percent=current['er_percent'], val_rollout_status='complete',
                                      val_rollout_episodes=args.rollout_episodes)
                    except (ValueError, RuntimeError) as error:
                        record.update(val_rollout_status='FAIL', val_rollout_error=str(error))
                    record['val_rollout_seconds'] = time.perf_counter() - rollout_started
                    validation_seconds += record['val_rollout_seconds']
                checkpoints.select(step, validation['e1'], er_percent=record.get('val_er_percent'),
                                   rollout_status=record.get('val_rollout_status'))
            record['elapsed_seconds'] = time.perf_counter() - started
            records.append(record)
            handle.write(json.dumps(record) + '\n')
            if step == 1 or step % args.log_every == 0 or 'val_e1' in record:
                handle.flush()
                print(json.dumps(record), flush=True)
    final = Simulator(str(args.output / 'best'), str(device))
    rollout_count = min(args.rollout_episodes, val_limit)
    rollout_failure = None
    rollout_started = time.perf_counter()
    try:
        rollout, details = evaluate_rollout(final, rollout_data(), batch_size=min(args.batch_size, rollout_count),
                                             max_episodes=rollout_count)
        np.savez_compressed(args.output / 'val_rollout_errors.npz', **details)
    except (ValueError, RuntimeError) as error:
        rollout_failure = str(error)
        rollout = {'status': 'FAIL', 'error': rollout_failure}
    validation_seconds += time.perf_counter() - rollout_started
    summary = {
        'status': 'complete' if rollout_failure is None else 'rollout_failed',
        'purpose': args.purpose, 'initial_val_e1': initial['e1'],
        'train_through_correction': args.train_through_correction, 'inference_settings': inference_settings,
        'initial_parameters_sha256': manifest['initial_parameters_sha256'],
        'best_val_e1': best_e1, 'best_step': best_step,
        'best_val_er_percent': checkpoints.best_er['er_percent'] if checkpoints.best_er else None,
        'best_er_step': checkpoints.best_er['step'] if checkpoints.best_er else None,
        'best_er_checkpoint': str((args.output/'best_er'/'model.pt').resolve()) if checkpoints.best_er else None,
        'retained_validation_snapshots': len(checkpoints.steps),
        'lr_schedule': args.lr_schedule, 'last_learning_rate': records[-1]['learning_rate'],
        'improved_over_initial': best_e1 < initial['e1'],
        'training_window_indices_sha256': sampled_index_digest.hexdigest(),
        'validation_windows': args.val_windows, 'validation_episodes': val_limit,
        'first_batch_particle_rms_mm': records[0]['particle_rms_mm'],
        'last_batch_particle_rms_mm': records[-1]['particle_rms_mm'],
        'val_rollout': rollout, 'elapsed_seconds': time.perf_counter() - started,
        'timing': {'dataset_loading_seconds': data_loading_seconds, 'training_update_seconds': update_seconds,
                   'validation_seconds': validation_seconds, 'updates_per_second': args.steps/update_seconds,
                   'sampled_windows_per_second': args.steps*args.batch_size/update_seconds,
                   'note': 'Update time includes sampling, CPU features, transfer, forward/backward, optimizer and scalar synchronization; '
                           'excludes validation/checkpoint IO. Validation includes initial/final and optional intermediate rollout.'},
        'cached_train_scenes': len(cache.values),
        'best_checkpoint': str((args.output / 'best' / 'model.pt').resolve()),
        'note': 'First/last batches differ; use fixed-window val E1 to judge improvement. No test scores.'}
    if device.type == 'cuda':
        torch.cuda.synchronize(device)
        summary.update(peak_allocated_mib=torch.cuda.max_memory_allocated(device) / 1024**2,
                       peak_reserved_mib=torch.cuda.max_memory_reserved(device) / 1024**2)
    (args.output / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(summary, indent=2), flush=True)
    if rollout_failure is not None:
        raise RuntimeError('Training weights saved, but autoregressive validation failed; inspect summary.json.')
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--purpose', choices=('smoke', 'pilot', 'train'), default='smoke')
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--steps', type=int, default=200)
    parser.add_argument('--batch-size', type=int, default=128)
    parser.add_argument('--lr', type=float, default=3e-4)
    parser.add_argument('--lr-schedule', choices=('constant', 'cosine'), default='constant')
    parser.add_argument('--min-lr', type=float, help='Cosine endpoint; defaults to one tenth of the initial rate.')
    parser.add_argument('--lr-decay-start', type=int, default=0, help='Number of flat-rate updates before cosine decay.')
    parser.add_argument('--contact-mode', choices=('none', 'zeros', 'geometry'), default='none')
    parser.add_argument('--position-correction', choices=('none', 'attachments'), default='none',
                        help='Inference/checkpoint correction, also used for validation and model selection.')
    parser.add_argument('--attachment-tolerance-mm', type=float, default=0)
    parser.add_argument('--train-through-correction', action='store_true',
                        help='Compute the training loss after the configured attachment correction.')
    parser.add_argument('--seed', type=int, default=4281)
    parser.add_argument('--max-train-episodes', type=int)
    parser.add_argument('--val-windows', type=int, default=512)
    parser.add_argument('--val-episodes', type=int, default=50)
    parser.add_argument('--rollout-episodes', type=int, default=8)
    parser.add_argument('--rollout-every', type=int, default=0,
                        help='Optional latest-checkpoint rollout interval; multiple of validate-every. 0 disables.')
    parser.add_argument('--validate-every', type=int, default=100)
    parser.add_argument('--log-every', type=int, default=20)
    args = parser.parse_args()
    run(args)


if __name__ == '__main__':
    main()
