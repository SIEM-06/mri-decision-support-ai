"""The bundled sample patient: opens in seconds, offline, without a model file.

backend/assets/sample/ holds one real public scan (see README.md there) and the masks the real model drew on it.
There is no public follow-up scan of this patient, so the second study is *made by the computer*: the same scan
with the tumour area smoothly squeezed (shrink_lesion). Its name, note and patient label say so.
Only the masks are stored; everything measured is measured again when the sample is opened.
"""

from __future__ import annotations

import json
import shutil
import tempfile
import threading
from datetime import datetime, timedelta
from pathlib import Path

import nibabel as nib
import numpy as np
from scipy import ndimage

from backend.cases import CaseStore, measure, new_case, now
from backend.model_info import published_scores
from backend.provenance import sha256_file
from backend.quality import quality_warnings, sequence_facts
from backend.scans import Scan, clean_image
from src.brats.data import MODALITIES

ASSETS = Path(__file__).resolve().parent / "assets" / "sample"
IDS = ("ornek-1", "ornek-2")            # fixed, so opening the sample twice gives the same two cases
PATIENT = "ÖRNEK hasta (açık veri)"
NAMES = ("ÖRNEK · gerçek çekim (açık veri)", "ÖRNEK · yapay takip çekimi (bilgisayarla üretildi)")
STUDY_DATES = ("2026-01-05", "2026-04-05")
_SOURCE_NOTE = ("Görüntü açık veridir: Medical Segmentation Decathlon, Task01 ({case}), CC BY-SA 4.0. Bu çekim modelin "
                "eğitim verisinde de bulunmuş olabilir; aracın nasıl çalıştığını gösterir, doğruluğunu değil. "
                "Çalışma tarihi temsilîdir.")
_NOTES = (
    "ÖRNEK. " + _SOURCE_NOTE,
    "ÖRNEK. Yapay takip çekimi: bilgisayarla üretildi. İlk çekimin tümör bölgesi düzgün biçimde küçültüldü; "
    "gerçek bir takip çekimi değildir ve tedavi yanıtını göstermez. " + _SOURCE_NOTE,
)
_lock = threading.Lock()


def shrink_lesion(scans: dict[str, np.ndarray], centre: list[int], radius: float, strength: float,
                  edge: float) -> dict[str, np.ndarray]:
    """Squeeze the tissue around ``centre`` (voxel) inward, the same way in all four sequences.

    Every voxel within ``radius`` takes its value from a point further out along the same line:
        source distance = r * (1 + strength * (1 - (r / radius)²)²)
    At the centre that is (1 + strength) times as far, so structures there become smaller by that factor; the
    effect fades to nothing at ``radius`` and, over ``edge`` voxels, toward the brain surface, so the skull line
    does not move. There is no randomness: the same input always gives the same output.
    """
    shape = next(iter(scans.values())).shape
    half = int(np.ceil(radius))
    box = tuple(slice(max(0, c - half), min(n, c + half + 1)) for c, n in zip(centre, shape))
    # Distance to the nearest voxel outside the brain, computed on a slightly larger box so its rim is right.
    wide = tuple(slice(max(0, b.start - 32), min(n, b.stop + 32)) for b, n in zip(box, shape))
    inside = np.any([data[wide] > 0 for data in scans.values()], axis=0)
    inside = ndimage.binary_fill_holes(inside)
    depth = ndimage.distance_transform_edt(inside)[tuple(
        slice(b.start - w.start, b.stop - w.start) for b, w in zip(box, wide))]
    fade = np.clip(depth / edge, 0.0, 1.0)
    fade = fade * fade * (3 - 2 * fade)         # smooth at both ends

    offset = np.stack(np.meshgrid(*[np.arange(b.start, b.stop) - c for b, c in zip(box, centre)], indexing="ij"))
    r2 = np.clip((offset.astype(np.float64) ** 2).sum(axis=0) / radius**2, 0.0, 1.0)
    stretch = strength * (1.0 - r2) ** 2 * fade
    points = np.stack([o * (1.0 + stretch) + c for o, c in zip(offset, centre)])

    result = {}
    for name, data in scans.items():
        moved = ndimage.map_coordinates(data.astype(np.float64), points, order=1, mode="nearest")
        result[name] = data.copy()
        result[name][box] = np.rint(moved).astype(data.dtype)
    return result


def follow_up_scans(assets: Path = ASSETS) -> tuple[dict[str, np.ndarray], np.ndarray]:
    """(the artificial second study, affine), generated from the stored first study."""
    info = json.loads((assets / "sample.json").read_text(encoding="utf-8"))
    images = {m: nib.load(assets / f"{m}.nii.gz", mmap=False) for m in MODALITIES}
    scans = {m: np.asarray(image.dataobj) for m, image in images.items()}
    return shrink_lesion(scans, **info["deformation"]), images["flair"].affine


def _build(store: CaseStore, number: int) -> None:
    """Create sample case ``number`` (0 or 1) as a finished case."""
    info = json.loads((ASSETS / "sample.json").read_text(encoding="utf-8"))
    study = info["studies"][number]
    staging = Path(tempfile.mkdtemp(dir=store.cases_dir, prefix=".yukleme-"))
    try:
        if number == 0:
            for modality in MODALITIES:
                shutil.copyfile(ASSETS / f"{modality}.nii.gz", staging / f"{modality}.nii.gz")
        else:
            scans, affine = follow_up_scans()
            for modality, data in scans.items():
                nib.save(clean_image(Scan(data, affine)), staging / f"{modality}.nii.gz")
        shutil.copyfile(ASSETS / study["mask"], staging / "seg.nii.gz")

        seg = nib.load(staging / "seg.nii.gz", mmap=False)
        labels = np.asarray(seg.dataobj)
        facts = {}
        for modality in MODALITIES:
            image = nib.load(staging / f"{modality}.nii.gz", mmap=False)
            facts[modality] = sequence_facts(image, np.asarray(image.dataobj))
        analysis, summary = measure(labels, seg.affine, staging / "flair.nii.gz")
        model = info["model"] | (published_scores(info["model"]["sha256"]) or {})
        store.add_folder(staging, new_case(
            IDS[number], NAMES[number], labels.shape, status="done", patient=PATIENT,
            study_date=STUDY_DATES[number], warnings=quality_warnings(facts),
            # One second apart, so the follow-up is listed as the newer one.
            created_at=(datetime.now() + timedelta(seconds=number)).isoformat(timespec="seconds"),
            finished_at=now(), analysis=analysis, summary=summary, model=model,
            # The mask was drawn when the sample was made, with the versions recorded then; only the measuring is new.
            provenance=study["provenance"] | {
                "input_sha256": {m: sha256_file(staging / f"{m}.nii.gz") for m in MODALITIES}},
            sample=True, sample_note=_NOTES[number].format(case=info["source_case"]),
        ))
    finally:
        shutil.rmtree(staging, ignore_errors=True)


def open_sample(store: CaseStore) -> dict:
    """Make sure both sample studies exist (creating only what is missing) and return the newer one."""
    with _lock:
        for number, case_id in enumerate(IDS):
            case = store.get(case_id)
            if case and case.get("broken"):
                store.delete(case_id)
                case = None
            if case is None:
                _build(store, number)
    return store.get(IDS[1])
