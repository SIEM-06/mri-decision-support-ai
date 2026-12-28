"""NeuraScan v4.2 training on Kaggle: the v4 training notebook with another patient split and repetition table.

Runs the code cells of kaggle_egitim_v4.ipynb in order. Input: neurascan-v4-set and neurascan-v4-veri; from the second
session on also this notebook's own output, NOT that of neurascan-v4-egitim. Test patients are not measured here.
"""

import json
from pathlib import Path

CHANGES = {
    'FIT_HOURS = SESSIONS * (SAFE_END - OVERHEAD_HOURS) - EVAL_HOURS': 'FIT_HOURS = 11.5',
    'WORKING / "segresnet_v4"': 'WORKING / "segresnet_v42"',
    'REPO / "results/v4_veri/split.json"': 'REPO / "results/v42_veri/split.json"',
    'REPO / "results/v4_veri/repeat.json"': 'REPO / "results/v42_veri/repeat.json"',
    '"neurascan_v4_sonuc.zip"': '"neurascan_v42_sonuc.zip"',
}


def cells(notebook: Path) -> list[str]:
    code = ["".join(c["source"]) for c in json.loads(notebook.read_text(encoding="utf-8"))["cells"] if c["cell_type"] == "code"]
    for old, new in CHANGES.items():
        if sum(c.count(old) for c in code) != 1:
            raise ValueError(f"Expected exactly once in the v4 notebook: {old}")
        code = [c.replace(old, new) for c in code]
    return code


if __name__ == "__main__":
    for number, source in enumerate(cells(Path("/tmp/boot/notebooks/kaggle_egitim_v4.ipynb"))):
        exec(compile(source, f"cell {number}", "exec"), globals())
