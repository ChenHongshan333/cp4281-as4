"""Project paths shared by scripts and tests; importing this has no side effects."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
OUTPUTS_DIR = PROJECT_ROOT / 'outputs'
TEMP_DIR = PROJECT_ROOT / '.tmp'
MATPLOTLIB_DIR = TEMP_DIR / 'matplotlib'
PART1_REPORT_DIR = PROJECT_ROOT / 'reports' / 'part1'
