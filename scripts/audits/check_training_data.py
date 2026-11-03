"""Read-only full train/val header check before requesting a GPU.

Uses existing NumPy only. Does not import Torch, read trajectories or open test
files. Training repeats this check and verifies the loaded counts independently.
"""

import argparse
import json
from pathlib import Path
import sys

from learned_sim.training_inventory import inspect_training_splits


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', required=True, type=Path)
    args = parser.parse_args()
    try:
        metadata = json.loads((args.root / 'meta.json').read_text(encoding='utf-8'))
        if (metadata.get('status') != 'complete' or metadata.get('purpose') != 'dataset'
                or metadata.get('generated_counts') != {'train': 90000, 'val': 5000, 'test': 5000}
                or metadata.get('simulation', {}).get('binding') != 'pyb2d3'
                or metadata.get('simulation', {}).get('frames') != 300
                or metadata.get('simulation', {}).get('fps') != 60):
            raise ValueError('Expected completed own-generator formal metadata (90k/5k/5k, 300 frames, 60 Hz).')
        inventory = inspect_training_splits(args.root, metadata['generated_counts'], require_complete=True)
    except (OSError, ValueError, KeyError) as error:
        print(json.dumps({'status': 'FAIL', 'error': str(error), 'torch_imported': 'torch' in sys.modules}, indent=2))
        raise SystemExit(1)
    print(json.dumps({'status': 'PASS', 'torch_imported': 'torch' in sys.modules,
                      'root': str(args.root.resolve()), **inventory}, indent=2))


if __name__ == '__main__':
    main()
