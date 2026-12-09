"""Create a DEMO model and a sample case from fake data, to try the interface.

    python -m backend.make_demo

Takes a few minutes on a CPU (about five on a two-core machine). The demo model is trained on synthetic
spheres, not on patients: it exists only so the screens can be exercised
before the real model is trained. The UI and reports label it clearly.
"""

from __future__ import annotations

import shutil
import tempfile
from pathlib import Path

from src.brats.data import MODALITIES, find_cases
from src.brats.synthetic import make_synthetic_dataset
from src.brats.train import train

ROOT = Path(__file__).resolve().parent.parent


def make_demo(models_dir: Path = ROOT / "models", demo_case_dir: Path = ROOT / "data" / "demo_case",
              epochs: int = 40) -> Path:
    with tempfile.TemporaryDirectory() as tmp:
        data = make_synthetic_dataset(Path(tmp) / "data", num_cases=16, shape=(64, 64, 64), seed=1)
        run = Path(tmp) / "run"
        train(data, run, epochs=epochs, roi_size=(48, 48, 48), init_filters=8, batch_size=2,
              lr=2e-3, num_workers=0)
        models_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy(run / "best_model.pt", models_dir / "demo_model.pt")

        # A separate fake patient the demo model has never seen.
        sample = make_synthetic_dataset(Path(tmp) / "sample", num_cases=1, shape=(64, 64, 64), seed=99)
        case = find_cases(sample)[0]
        demo_case_dir.mkdir(parents=True, exist_ok=True)
        for modality, path in zip(MODALITIES, case["image"]):
            shutil.copy(path, demo_case_dir / f"{modality}.nii.gz")
    return models_dir / "demo_model.pt"


if __name__ == "__main__":
    import logging

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    path = make_demo()
    print(f"\nDemo model hazır: {path}\nŞimdi `python -m backend` ile arayüzü aç ve 'Örnek vaka' düğmesine bas.")
