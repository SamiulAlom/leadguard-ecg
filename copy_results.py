"""Copy the derived result tables (CSV and JSON only) from a finished run into results/.

Usage: python copy_results.py PATH_TO_OUTPUTS_FOLDER

Only aggregate tables and record-identifier lists are copied. Raw signals, arrays (.npy, .npz) and
checkpoints (.pt) are never copied.
"""
import shutil, sys
from pathlib import Path

SRC = Path(sys.argv[1])
DST = Path(__file__).resolve().parent / "results"

# Tables already released with this repository.
FOLDERS = ["r01", "r01b", "r03", "r04", "r05_headers", "r06_internal", "r05", "r06", "r07"]

for folder in FOLDERS:
    for f in sorted((SRC / folder).glob("*")):
        if f.suffix.lower() in {".csv", ".json"}:
            (DST / folder).mkdir(parents=True, exist_ok=True)
            shutil.copy2(f, DST / folder / f.name)
            print("copied", folder + "/" + f.name)
