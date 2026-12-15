"""Turn src_*.py files (cells split at '# %%') into notebooks: python build_nb.py src_01_data_audit.py 01_data_audit_CPU.ipynb"""
import sys, json, re
src, dst = sys.argv[1:3]; cells = []; text = open(src, encoding="utf8").read()
mode = [q.split("=")[1] for q in sys.argv if q.startswith("--mode=")]      # value of RUN_MODE given to the source
if "--launch" in sys.argv:      # the notebook runs the source file itself, cell by cell, so the executed code is the hashed file
    head = re.split(r"(?m)^# %%", text)[1]; text = f"# %%{head}# %%\nimport os, sys\nfrom pathlib import Path\nROOT = Path(os.environ.get('PAPER_ROOT', '.')).resolve(); sys.path.insert(0, str(ROOT)); import lgeval\n{f'RUN_MODE = {mode[0]!r}' if mode else ''}\nlgeval.run_source(ROOT / '{src}', globals())\n"
for part in re.split(r"(?m)^# %%", text)[1:]:
    head, _, body = part.partition("\n"); body = body.strip("\n")
    if "[markdown]" in head: cells.append(dict(cell_type="markdown", metadata={}, source="\n".join(re.sub(r"^# ?", "", l) for l in body.splitlines())))
    else: cells.append(dict(cell_type="code", metadata={}, execution_count=None, outputs=[], source=body))
for i, c in enumerate(cells): c["id"] = f"c{i}"; c["source"] = c["source"].splitlines(keepends=True)
json.dump(dict(cells=cells, metadata=dict(kernelspec=dict(name="python3", display_name="Python 3", language="python"), language_info=dict(name="python")), nbformat=4, nbformat_minor=5), open(dst, "w", encoding="utf8"), indent=1)
print(dst, len(cells), "cells")
