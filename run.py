import os
import subprocess
import sys
from pathlib import Path

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
root = Path(__file__).resolve().parent
subprocess.run([sys.executable, "walkthrough.py"], cwd=root, check=True)

from contextlib import redirect_stdout
from classification import classify
from shopping import shopping
from plots import plots
from walkthrough import OUT

for name, action in [("classification", classify), ("clustering", shopping)]:
    log = OUT / (name + ".txt")
    with log.open("w", encoding="utf-8") as stream, redirect_stdout(stream):
        result = action()
    print(log.read_text(encoding="utf-8"), flush=True)
plots(*result)
subprocess.run([sys.executable, "checks.py"], cwd=root, check=True)
