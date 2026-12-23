import os
import shutil
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PAPER_DIR = os.path.join(ROOT, "paper")
PDFLATEX = shutil.which("pdflatex") or "/Library/TeX/texbin/pdflatex"
BIBTEX = shutil.which("bibtex") or "/Library/TeX/texbin/bibtex"

steps = [
    [PDFLATEX, "-interaction=nonstopmode", "-halt-on-error", "main.tex"],
    [BIBTEX, "main"],
    [PDFLATEX, "-interaction=nonstopmode", "-halt-on-error", "main.tex"],
    [PDFLATEX, "-interaction=nonstopmode", "-halt-on-error", "main.tex"],
]

for idx, cmd in enumerate(steps, 1):
    print(f"=== Step {idx}: {' '.join(cmd)} ===")
    res = subprocess.run(cmd, cwd=PAPER_DIR, capture_output=True, text=True, errors="replace")
    if res.returncode != 0:
        print("FAILED!")
        print(res.stdout[-2500:])
        print(res.stderr[-1000:])
        sys.exit(res.returncode)
    if cmd[0] == BIBTEX:
        print(res.stdout.strip())

# Summarize final log
log_path = os.path.join(PAPER_DIR, "main.log")
with open(log_path, "r", errors="replace") as f:
    log_txt = f.read()

for line in log_txt.splitlines():
    if any(k in line for k in ["Output written on", "Warning:", "Undefined", "Overfull"]):
        print(" ", line)
