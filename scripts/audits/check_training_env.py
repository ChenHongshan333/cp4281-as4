"""Inspect an existing environment without installing packages or training.

Default mode uses only the standard library and never imports PyTorch. Run
--gpu-smoke only inside an allocated GPU job to check CUDA forward/backward.
Dataset checks read meta.json and count shard filenames; no episodes are loaded.
"""

import argparse
from importlib import metadata, util
import json
import os
from pathlib import Path
import platform
import shutil
import sys


def inventory(data_root=None):
    packages = {}
    for name in ('numpy', 'torch', 'pyb2d3'):
        try:
            version = metadata.version(name)
        except metadata.PackageNotFoundError:
            version = None
        spec = util.find_spec(name)
        packages[name] = {'version': version, 'module_path': spec.origin if spec else None}
    result = {
        'mode': 'inventory_only', 'python': sys.version,
        'executable': sys.executable, 'prefix': sys.prefix,
        'base_prefix': sys.base_prefix, 'host': platform.node(),
        'platform': platform.platform(), 'packages': packages,
        'slurm': {key: os.environ.get(key) for key in
                  ('SLURM_JOB_ID', 'SLURM_JOB_PARTITION', 'CUDA_VISIBLE_DEVICES')},
        'temp_directory': os.environ.get('TMPDIR') or os.environ.get('TEMP'),
        'torch_imported': 'torch' in sys.modules,
    }
    if data_root is not None:
        root = Path(data_root).expanduser().resolve()
        meta_path = root / 'meta.json'
        dataset = {'root': str(root), 'meta_exists': meta_path.is_file(),
                   'shards': {split: len(list((root / split).glob('shard_*.npz')))
                              for split in ('train', 'val', 'test')}}
        if meta_path.is_file():
            meta = json.loads(meta_path.read_text(encoding='utf-8'))
            dataset.update(status=meta.get('status'), generated_counts=meta.get('generated_counts'))
        result['dataset'] = dataset
    usage = shutil.disk_usage(Path.cwd())
    result['filesystem_free_gib'] = round(usage.free / 1024**3, 2)
    result['note'] = 'Filesystem free space is not a personal quota or a GPU allocation.'
    return result


def gpu_smoke():
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError('PyTorch cannot access CUDA in this process.')
    device = torch.device('cuda:0')
    properties = torch.cuda.get_device_properties(device)
    torch.cuda.reset_peak_memory_stats(device)
    # Small hardware probe only: no simulator, optimizer, or model training.
    values = torch.ones((64, 64), device=device, requires_grad=True)
    loss = (values @ values.T).square().mean()
    loss.backward()
    torch.cuda.synchronize(device)
    if not torch.isfinite(loss).item() or not torch.isfinite(values.grad).all().item():
        raise RuntimeError('CUDA forward/backward produced non-finite values.')
    return {'status': 'PASS', 'torch': torch.__version__,
            'cuda_runtime': torch.version.cuda, 'visible_devices': torch.cuda.device_count(),
            'device_used': str(device), 'name': properties.name,
            'total_memory_gib': round(properties.total_memory / 1024**3, 3),
            'peak_allocated_mib': round(torch.cuda.max_memory_allocated(device) / 1024**2, 3),
            'peak_reserved_mib': round(torch.cuda.max_memory_reserved(device) / 1024**2, 3),
            'note': 'Tiny tensor forward/backward only; not the final 256-scene model benchmark.'}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root', type=Path)
    parser.add_argument('--gpu-smoke', action='store_true')
    parser.add_argument('--output', type=Path, help='Optional JSON report; refuses existing files.')
    args = parser.parse_args()
    if args.output is not None and args.output.exists():
        parser.error(f'Output already exists: {args.output}')
    if args.output is not None and args.data_root is not None:
        if args.output.resolve().is_relative_to(args.data_root.expanduser().resolve()):
            parser.error('Reports must be outside the dataset directory.')
    result = inventory(args.data_root)
    failed = False
    if args.gpu_smoke:
        result['mode'] = 'inventory_and_gpu_smoke'
        try:
            result['gpu_smoke'] = gpu_smoke()
        except Exception as error:
            result['gpu_smoke'] = {'status': 'FAIL', 'error': f'{type(error).__name__}: {error}'}
            failed = True
    report = json.dumps(result, indent=2) + '\n'
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open('x', encoding='utf-8') as handle:
            handle.write(report)
    print(report, end='')
    if failed:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
