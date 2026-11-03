"""Copy inference sources and a supplied checkpoint into a standalone submission.

Development sources remain in learned_sim/. An existing destination is never
overwritten. This command packages weights supplied by the caller; it does not
train a model or certify its accuracy.
"""

import argparse
from pathlib import Path
import shutil

from learned_sim.model import CHECKPOINT_NAME
from learned_sim.predict import Simulator
from rigid_sim.paths import PROJECT_ROOT

SOURCE_DIR = PROJECT_ROOT / 'learned_sim'
SOURCE_FILES = ('__init__.py', 'predict.py', 'model.py', 'contact_features.py',
                'attachments.py', 'requirements.txt')


def package(weights_dir, output):
    output = Path(output).resolve()
    if output.exists():
        raise FileExistsError(f'Destination already exists; choose a fresh directory: {output}')
    if output.is_relative_to(SOURCE_DIR.resolve()):
        raise ValueError('Submission output must be outside learned_sim/.')
    # Validate architecture/history and complete state dict before creating output.
    Simulator(str(weights_dir), device='cpu')
    sources = [SOURCE_DIR / name for name in SOURCE_FILES]
    sources.append(Path(weights_dir).resolve() / CHECKPOINT_NAME)
    for source in sources:
        if not source.is_file():
            raise FileNotFoundError(source)
    output.mkdir(parents=True, exist_ok=False)
    for source in sources:
        shutil.copyfile(source, output / source.name)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--weights-dir', type=Path, required=True,
                        help='Directory containing the trained model.pt to submit.')
    parser.add_argument('--output', type=Path, default=PROJECT_ROOT / 'submission')
    args = parser.parse_args()
    output = package(args.weights_dir, args.output)
    print(f'Submission bundle: {output}')


if __name__ == '__main__':
    main()
