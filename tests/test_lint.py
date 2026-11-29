"""The converter passes pyflakes."""
import subprocess
import sys

from helpers import REPO


def test_pyflakes_clean():
    proc = subprocess.run([sys.executable, "-m", "pyflakes", "yang4owl.py"], cwd=REPO, capture_output=True, text=True)
    assert proc.returncode == 0, proc.stdout + proc.stderr
