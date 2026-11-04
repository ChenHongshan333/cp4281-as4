"""Build a source-only cluster archive from the project root; no dependencies."""

import argparse
import hashlib
import json
from pathlib import Path
import zipfile

from rigid_sim.paths import OUTPUTS_DIR, PROJECT_ROOT


def package(output):
    paths = [PROJECT_ROOT / name for name in ('README.md', 'assignment.md', '.gitignore', '.gitattributes')]
    for folder, pattern in [('rigid_sim', '*.py'), ('learned_sim', '*.py'),
                            ('learned_sim', 'requirements.txt'), ('scripts', '*.py'), ('tests', '*.py'),
                            ('cluster', '*.sbatch'), ('reports/part1', '*.md'),
                            ('reports/part2', '*.md'), ('reports/part2', '*.json')]:
        paths.extend((PROJECT_ROOT / folder).rglob(pattern))
    paths = sorted(set(paths))
    manifest = {p.relative_to(PROJECT_ROOT).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
                for p in paths}
    output = Path(output).resolve()
    if output in paths:
        raise ValueError('Archive cannot replace a source file.')
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + '.partial')
    try:
        with zipfile.ZipFile(temporary, 'w', compression=zipfile.ZIP_DEFLATED) as archive:
            for path in paths:
                info = zipfile.ZipInfo(path.relative_to(PROJECT_ROOT).as_posix())
                info.compress_type = zipfile.ZIP_DEFLATED
                archive.writestr(info, path.read_bytes())
            info = zipfile.ZipInfo('SOURCE_MANIFEST.json')
            info.compress_type = zipfile.ZIP_DEFLATED
            archive.writestr(info, json.dumps(manifest, indent=2))
        temporary.replace(output)
    finally:
        if temporary.exists():
            temporary.unlink()
    print(f'Source archive: {output} ({output.stat().st_size:,} bytes; {len(paths)} files plus manifest)')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path,
                        default=OUTPUTS_DIR / 'section_1_7' / 'cluster_source_structured.zip')
    package(parser.parse_args().output)


if __name__ == '__main__':
    main()
