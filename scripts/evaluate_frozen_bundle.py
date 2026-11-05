"""Use the existing metric runner with Simulator imported from the actual bundle.

The development MLP constructor is replaced before evaluation starts. All metric,
sampling, trajectory masking, diagnostic and output routines remain unchanged.
"""

import importlib.util
import json
from pathlib import Path
import sys

from scripts.freeze_interaction_submission import sha


def load_bundle_simulator(weights_dir, device='cuda'):
    bundle = Path(weights_dir).resolve()
    name = '_frozen_interaction_bundle'
    if name in sys.modules:
        raise RuntimeError('Load one frozen bundle per evaluator process.')
    spec = importlib.util.spec_from_file_location(name, bundle / '__init__.py',
                                                submodule_search_locations=[str(bundle)])
    package = importlib.util.module_from_spec(spec)
    sys.modules[name] = package
    spec.loader.exec_module(package)
    predict = importlib.import_module(name + '.predict')
    return predict.Simulator(str(bundle), device=device)


def main():
    from scripts import evaluate
    evaluate.Simulator = load_bundle_simulator
    evaluate.main()
    # The runner's legacy source list includes unused development inference
    # files. Record the actual inference closure explicitly alongside it.
    output = Path(sys.argv[sys.argv.index('--output') + 1])
    bundle = Path(sys.argv[sys.argv.index('--weights-dir') + 1])
    path = output / 'scores.json'
    score = json.loads(path.read_text(encoding='utf-8'))
    score['predictor'] = 'frozen_standalone_bundle'
    score['inference_bundle_sha256'] = {p.name: sha(p) for p in bundle.iterdir()}
    score['source_sha256']['scripts/evaluate_frozen_bundle.py'] = sha(Path(__file__))
    score['inference_note'] = 'Simulator executes from the frozen bundle; development predict/model entries in source_sha256 are unused legacy runner imports.'
    path.write_text(json.dumps(score, indent=2) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
