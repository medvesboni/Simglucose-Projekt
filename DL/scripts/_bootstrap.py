"""
Puts the repository root on sys.path so the scripts can `import DL...` when run as
`python DL/scripts/<name>.py` from anywhere. Every script imports this module first.
"""
import sys
from pathlib import Path

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))
