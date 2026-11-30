"""Working evidence stays outside the submission; use a fresh directory for a new publication."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
WORK = Path(os.environ.get('LAB04_RELEASE_WORK') or ROOT / '源码/.local/lab04-final-20261130').resolve()
MATERIALS = WORK / 'materials'
# Video-only release: the verified Office files and their original rendering evidence stay untouched.
DEMO_RELEASE = Path(os.environ.get('LAB04_RELEASE_WORK') or ROOT / '源码/.local/lab04-dog-demo-20261130').resolve()
