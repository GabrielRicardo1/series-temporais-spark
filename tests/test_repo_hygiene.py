"""Published files must not carry local machine paths or tool attribution."""
import re
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
TEXT = {".py", ".md", ".ipynb", ".csv", ".json", ".yml", ".yaml", ".sql", ".txt", ".ps1", ".sh"}
LOCAL_PATH = re.compile(r"[A-Za-z]:(\\\\|\\|/)Users(\\\\|\\|/)[^\\/\"\s]+")
ATTRIBUTION = re.compile(r"co-authored-by|generated with \[?claude", re.IGNORECASE)


def tracked_files():
    try:
        out = subprocess.run(["git", "ls-files"], cwd=ROOT, capture_output=True, text=True, check=True)
    except (OSError, subprocess.CalledProcessError):
        pytest.skip("not a git checkout")
    me = Path(__file__).resolve()
    files = [ROOT / p for p in out.stdout.splitlines() if Path(p).suffix in TEXT]
    return [p for p in files if p.resolve() != me]


def test_no_local_user_paths_or_attribution():
    bad = []
    for path in tracked_files():
        text = path.read_text(encoding="utf-8", errors="ignore")
        if LOCAL_PATH.search(text) or ATTRIBUTION.search(text):
            bad.append(str(path.relative_to(ROOT)))
    assert not bad, f"local paths or attribution in: {bad}"
