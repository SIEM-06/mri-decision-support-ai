"""Change map: where did the tumour grow, shrink or stay between two dates?

    result = change_map(Study("old_t1ce.nii.gz", "old_seg.nii.gz"), Study("new_t1ce.nii.gz", "new_seg.nii.gz"), "out")

1. The earlier scan is laid over the later one (register.py).
2. The earlier mask is carried to the later scan's grid and the two are compared voxel by voxel.
3. ``change.nii.gz`` (whole tumour) and ``change_et.nii.gz`` (enhancing part) are written on the later
   scan's own grid: 0 nothing, 1 stayed, 2 new, 3 gone.

What it does NOT do: it does not say why something changed (treatment, surgery, tissue pushed aside, or the
mask drawn differently), predicts nothing and derives no response category.

If the two scans cannot be laid over each other convincingly there is no map, only the reason.
The numbers below come from docs/DEGISIM_HARITASI.md.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

import nibabel as nib
import numpy as np
from nibabel.affines import apply_affine, voxel_sizes
from scipy import ndimage

from src.brats.analysis import MIN_LESION_CM3
from src.brats.data import brats_labels_to_regions
from src.brats.numbers import tr_volume
from src.brats.orientation import from_lps, to_lps
from src.change.register import Volume, register, resample
from src.patience import patiently

ORDER = ("WT", "TC", "ET")                        # as shown to the user
_CHANNEL = {"TC": 0, "WT": 1, "ET": 2}            # order of brats_labels_to_regions
REGION_TEXT = {"WT": "tüm tümör", "TC": "çekirdek", "ET": "kontrast tutan bölge"}
FILES = {"WT": "change.nii.gz", "ET": "change_et.nii.gz"}
ALIGNED_FILE = "earlier_aligned.nii.gz"
STAYED, NEW, GONE = 1, 2, 3

# Below this the scans are not accepted as the same head. Measured: 12 real patients seen twice 0.42-0.87;
# wrong patients at most 0.27; a left-right mirrored scan of the right patient at most 0.34.
# A map 5 mm off never passed, one 3 mm off sometimes did: hence the second limit, for a warning.
MIN_QUALITY = 0.38
GOOD_QUALITY = 0.50
# Two masks of an unchanged tumour differ along their edge. This thickness times the surface of the tumour is the
# smallest change we believe. Segmenting the same head twice (17 patients) gave a median of 0.27 (WT), 0.13 (TC) and
# 0.14 mm (ET) with the v3 model; 2 patients went over the limit (v2: 5), because the model marked a clearly
# different region the second time; no edge limit covers that, so it is said in a warning ("mask_variation").
EDGE_MM = {"WT": 1.0, "TC": 1.0, "ET": 1.0}
# A separate new focus keeps at least this distance from everything marked before: more than the
# registration error (about 1 mm in real patients) plus the wobble of an edge.
NEW_FOCUS_GAP_MM = 3.0
# Tumour farther than this from the other scan's brain was not imaged there.
OUTSIDE_MM = 5.0
# Nothing larger than this is taken for a brain without its skull.
MAX_BRAIN_CM3 = 2300.0
# With more than this share of a tumour outside the other scan, there is nothing sensible to compare.
MAX_OUTSIDE = 0.25

NOTE = (
    "Harita, iki çekimdeki tümör işaretlerinin farkını gösterir. Farkın nedenini söylemez: tedavi, ameliyat, dokunun "
    "yer değiştirmesi ya da işaretin farklı çizilmesi aynı görünebilir. Yanıt kategorisi değildir."
)

_TOUCH = np.ones((3, 3, 3), dtype=bool)


class ChangeError(ValueError):
    """The files cannot be compared at all; the message is shown to the user."""


@dataclass(frozen=True)
class Study:
    """One date: a scan, the tumour mask on the same grid (labels 0, 1, 2, 4) and, if known, the brain mask."""

    reference_image: str | Path
    mask: str | Path
    brain_mask: str | Path | None = None


@dataclass(frozen=True)
class _Loaded:
    volume: Volume              # in LPS order
    regions: np.ndarray         # (3, i, j, k) bool
    stored_affine: np.ndarray   # as in the file
    brain_known: bool

    @property
    def voxel_cm3(self) -> float:
        return float(np.prod(voxel_sizes(self.volume.affine))) / 1000.0


# ---- reading ------------------------------------------------------------------------------
def _read(path: str | Path, name: str) -> tuple[np.ndarray, np.ndarray]:
    try:
        image = nib.load(str(path))
        data = np.asarray(image.dataobj)
    except Exception as exc:                       # nibabel raises many kinds for a broken file
        raise ChangeError(f"{name} okunamadı: dosya bozuk ya da NIfTI değil.") from exc
    if data.ndim == 4 and data.shape[3] == 1:
        data = data[..., 0]
    if data.ndim != 3 or min(data.shape) < 8 or data.dtype.kind not in "iufb":
        raise ChangeError(f"{name} üç boyutlu bir hacim değil.")
    affine = np.asarray(image.affine, dtype=np.float64)
    sizes = voxel_sizes(affine)
    if not np.isfinite(affine).all() or not ((sizes > 0.05) & (sizes < 20.0)).all():
        raise ChangeError(f"{name} dosyasındaki konum bilgisi geçersiz.")
    axes = affine[:3, :3] / sizes
    if np.abs(axes.T @ axes - np.eye(3)).max() > 1e-2:
        raise ChangeError(f"{name} eğik kesilmiş bir ızgarada (eksenler dik değil); karşılaştırılamaz.")
    return data, affine


def _find_head(image: np.ndarray, voxel_mm3: float) -> tuple[np.ndarray, bool]:
    """(where to look, is that surely the brain?) when no brain mask was given."""
    def largest(mask: np.ndarray) -> np.ndarray:
        blobs, _ = ndimage.label(mask)
        return blobs == int(np.argmax(np.bincount(blobs.ravel())[1:])) + 1

    # Skull-stripped: one piece, no bigger than a brain, and exactly 0 everywhere else.
    filled = image != 0
    if (~filled).mean() > 0.2 and filled.sum() * voxel_mm3 < MAX_BRAIN_CM3 * 1000 and largest(filled).sum() > 0.99 * filled.sum():
        return filled, True
    head = largest(image > (image.mean() + image.min()) / 2.0)
    return ndimage.binary_fill_holes(head), False


def _load(study: Study, name: str) -> _Loaded:
    image, affine = _read(study.reference_image, f"{name} görüntüsü")
    if not np.isfinite(image).all():
        raise ChangeError(f"{name} görüntüsünde geçersiz değerler var.")
    if image.min() == image.max():
        raise ChangeError(f"{name} görüntüsü boş (tek renk).")

    def same_grid(path: str | Path, what: str) -> np.ndarray:
        data, other = _read(path, f"{name} {what}")
        if data.shape != image.shape or not np.allclose(other, affine, atol=1e-2):
            raise ChangeError(f"{name} {what} görüntüyle aynı ızgarada değil.")
        return data

    labels = same_grid(study.mask, "tümör maskesi")
    if not np.isin(labels, (0, 1, 2, 3, 4)).all():
        raise ChangeError(f"{name} tümör maskesinde bilinmeyen etiketler var.")
    image = image.astype(np.float32)
    if study.brain_mask is not None:
        brain, known = same_grid(study.brain_mask, "beyin maskesi") > 0, True
    else:
        brain, known = _find_head(image, float(np.prod(voxel_sizes(affine))))
    if brain.sum() * np.prod(voxel_sizes(affine)) < 50_000:          # 50 cm³: no head holds so little brain
        raise ChangeError(f"{name} görüntüsünde beyin bulunamadı.")

    (image, lps), (labels, _), (brain, _) = (to_lps(a, affine) for a in (image, labels, brain))
    regions = brats_labels_to_regions(labels).astype(bool)
    return _Loaded(Volume(image, brain, regions[_CHANNEL["WT"]], lps), regions, affine, known)


# ---- measuring ------------------------------------------------------------------------------
def edge_shell_cm3(mask: np.ndarray, spacing: np.ndarray, edge_mm: float) -> float:
    """Volume of a shell of thickness ``edge_mm`` along the surface of ``mask``.

    On voxels thicker than 1 mm the edge is known less well, so the shell grows with the voxel in that direction.
    """
    total = 0.0
    voxel_mm3 = float(np.prod(spacing))
    padded = np.pad(mask, 1)
    for axis in range(3):
        faces = int((np.diff(padded, axis=axis)).sum())
        total += faces * voxel_mm3 / spacing[axis] * edge_mm * max(1.0, float(spacing[axis]))
    return float(total) / 1000.0


def _outside(regions: np.ndarray, affine: np.ndarray, matrix: np.ndarray, other: Volume) -> np.ndarray:
    """Voxels of the whole tumour that lie where the other scan shows no brain.

    ``matrix`` leads from this scan's mm to the other scan's mm.
    """
    whole = regions[_CHANNEL["WT"]]
    index = np.argwhere(whole)
    result = np.zeros(whole.shape, dtype=bool)
    if not len(index):
        return result
    there = apply_affine(np.linalg.inv(other.affine) @ matrix @ affine, index)
    nearest = np.clip(np.rint(there).astype(int), 0, np.array(other.brain.shape) - 1)
    # Distance to the brain, plus the way back to the edge of the picture for points beyond it.
    spacing = voxel_sizes(other.affine)
    to_brain = ndimage.distance_transform_edt(~other.brain, sampling=spacing)
    beyond = np.linalg.norm((there - nearest) * spacing, axis=1)
    far = to_brain[tuple(nearest.T)] + np.where(beyond > spacing.max(), beyond, 0.0) > OUTSIDE_MM
    result[tuple(index[far].T)] = True
    return result


def _new_foci(later: np.ndarray, earlier: np.ndarray, unseen: np.ndarray, affine: np.ndarray) -> list[dict]:
    """Pieces of the later tumour that touch nothing marked before, not even nearly. Largest first."""
    spacing = voxel_sizes(affine)
    voxel_cm3 = float(np.prod(spacing)) / 1000.0
    distance = ndimage.distance_transform_edt(~earlier, sampling=spacing) if earlier.any() else np.full(later.shape, np.inf)
    blobs, count = ndimage.label(later, structure=_TOUCH)
    foci = []
    for number, box in enumerate(ndimage.find_objects(blobs), start=1):
        piece = blobs[box] == number
        volume = float(piece.sum()) * voxel_cm3
        if volume < MIN_LESION_CM3 - 1e-9 or distance[box][piece].min() <= NEW_FOCUS_GAP_MM or unseen[box][piece].any():
            continue
        # A point to jump to: on the largest axial slice, the voxel nearest the middle.
        k = int(np.argmax(piece.sum(axis=(0, 1))))
        pixels = np.argwhere(piece[:, :, k])
        middle = pixels[np.argmin(((pixels - pixels.mean(axis=0)) ** 2).sum(axis=1))]
        index = np.array([*middle, k]) + [s.start for s in box]
        foci.append({"volume_cm3": volume, "key_mm": [float(v) for v in apply_affine(affine, index)]})
    return sorted(foci, key=lambda f: -f["volume_cm3"])


def _carry(regions: np.ndarray, affine: np.ndarray, matrix: np.ndarray, shape: tuple[int, ...], target: np.ndarray) -> np.ndarray:
    """The earlier masks (3, i, j, k) on the later scan's grid, each with the volume it had on its own grid.

    Each mask is interpolated as grey values and cut at a level. The usual level, one half, wears thin rims away
    (up to 17% of a region in our measurements); nearest neighbour keeps the volume but leaves a jagged surface that
    looks like change. So the level is chosen such that the volume stays what was measured.
    """
    voxel_ratio = float(np.prod(voxel_sizes(affine)) / np.prod(voxel_sizes(target)))
    result = np.zeros((len(regions), *shape), dtype=bool)
    to_target = np.linalg.inv(matrix @ target) @ affine
    for mask, carried in zip(regions, result):
        index = apply_affine(to_target, np.argwhere(mask))
        # Only what lies on the later grid can be found there.
        on_grid = ((index > -0.5) & (index < np.array(shape) - 0.5)).all(axis=1).sum()
        wanted = int(round(float(on_grid) * voxel_ratio))
        if wanted == 0:
            continue
        values = resample(mask, affine, matrix, shape, target)
        touched = values[values > 1e-3]
        level = np.partition(touched, len(touched) - wanted)[len(touched) - wanted] if wanted < len(touched) else 1e-3
        carried[...] = values >= level
    # Each region got its own level; keep ET inside TC inside WT all the same.
    result[_CHANNEL["TC"]] &= result[_CHANNEL["WT"]]
    result[_CHANNEL["ET"]] &= result[_CHANNEL["TC"]]
    return result


def _region(later: np.ndarray, earlier: np.ndarray, usable: np.ndarray, earlier_cm3: float, voxel_cm3: float) -> dict:
    def cm3(mask: np.ndarray) -> float:
        return float(np.count_nonzero(mask)) * voxel_cm3

    later_cm3 = cm3(later)
    return {
        "earlier_cm3": earlier_cm3,                # counted on the earlier scan's own grid
        "later_cm3": later_cm3,
        "grown_cm3": cm3(later & ~earlier & usable),
        "shrunk_cm3": cm3(earlier & ~later & usable),
        "stable_cm3": cm3(earlier & later),
        "percent": (later_cm3 - earlier_cm3) / earlier_cm3 * 100.0 if earlier_cm3 > 0 else None,
    }


# ---- the whole comparison -------------------------------------------------------------------
def _save(volume: np.ndarray, affine: np.ndarray, path: Path) -> None:
    """Write next to the target first, so a crash never leaves half a file under the real name."""
    part = path.with_name("part-" + path.name)
    nib.save(nib.Nifti1Image(from_lps(volume, affine), affine), str(part))
    patiently(os.replace, part, path)


def change_map(earlier: Study, later: Study, out_dir: str | Path) -> dict:
    """Compare two dates of one patient. Returns plain numbers, ready for JSON.

    registration             {ok, quality, rotation_deg, shift_mm}
    reason                   None, or {code, message}: why there is no map. Then everything below is empty.
    regions                  per WT, TC, ET: see _region; ``below_uncertainty`` is True when neither the grown nor
                             the shrunk part is larger than the uncertainty of the edge
    new_foci                 [{volume_cm3, key_mm}], key_mm in the later scan's scanner mm
    boundary_uncertainty_cm3 per region
    outside_cm3              {earlier, later}: tumour the other scan does not show; not counted as change
    warnings                 [{code, message}]
    files                    names written to out_dir
    """
    out = Path(out_dir)
    old, new = _load(earlier, "Önceki çekim"), _load(later, "Yeni çekim")
    out.mkdir(parents=True, exist_ok=True)
    for name in (*FILES.values(), ALIGNED_FILE):   # never leave the map of an earlier attempt behind
        (out / name).unlink(missing_ok=True)

    found = register(new.volume, old.volume)
    result = {
        "registration": {"ok": True, "quality": round(found.quality, 3),
                         "rotation_deg": found.rotation_deg, "shift_mm": found.shift_mm},
        "reason": None, "regions": None, "new_foci": [], "boundary_uncertainty_cm3": None,
        "outside_cm3": None, "warnings": [], "files": [], "note": NOTE,
    }

    def refuse(code: str, message: str) -> dict:
        result["registration"]["ok"] = False
        result["reason"] = {"code": code, "message": message}
        return result

    def warn(code: str, message: str) -> None:
        result["warnings"].append({"code": code, "message": message})

    if found.quality < MIN_QUALITY:
        return refuse("not_aligned", "İki çekim güvenilir biçimde üst üste getirilemedi; değişim haritası çıkarılmadı. Çekimlerin aynı "
                                     "hastaya ait olduğunu ve aynı tür görüntünün (ör. ikisi de kontrastlı T1) seçildiğini kontrol et.")

    shape, affine = new.volume.image.shape, new.volume.affine
    unseen_new = _outside(new.regions, affine, found.matrix, old.volume)
    unseen_old_native = _outside(old.regions, old.volume.affine, np.linalg.inv(found.matrix), new.volume)
    outside = {"earlier": float(unseen_old_native.sum()) * old.voxel_cm3, "later": float(unseen_new.sum()) * new.voxel_cm3}
    result["outside_cm3"] = outside
    whole = _CHANNEL["WT"]
    totals = {"earlier": float(old.regions[whole].sum()) * old.voxel_cm3, "later": float(new.regions[whole].sum()) * new.voxel_cm3}
    if any(outside[k] > MAX_OUTSIDE * totals[k] for k in outside if totals[k] > 0):
        return refuse("not_covered", "Tümörün önemli bir kısmı çekimlerden birinin görüş alanı dışında kalıyor; değişim haritası çıkarılmadı.")

    carried = _carry(old.regions, old.volume.affine, found.matrix, shape, affine)
    unseen = unseen_new | (resample(unseen_old_native, old.volume.affine, found.matrix, shape, affine) > 0)
    spacing = voxel_sizes(affine)
    regions, limits = {}, {}
    for name in ORDER:
        a, b = carried[_CHANNEL[name]], new.regions[_CHANNEL[name]]
        regions[name] = _region(b, a, ~unseen, float(old.regions[_CHANNEL[name]].sum()) * old.voxel_cm3, new.voxel_cm3)
        # Each date has its own edge; the thicker shell counts, also when a tumour is there on one date only.
        limits[name] = max(edge_shell_cm3(b, spacing, EDGE_MM[name]),
                           edge_shell_cm3(old.regions[_CHANNEL[name]], voxel_sizes(old.volume.affine), EDGE_MM[name]))
        moved = max(regions[name]["grown_cm3"], regions[name]["shrunk_cm3"])
        regions[name]["below_uncertainty"] = bool(limits[name] > 0 and moved <= limits[name])
    result["regions"], result["boundary_uncertainty_cm3"] = regions, limits
    result["new_foci"] = _new_foci(new.regions[whole], carried[whole], unseen_new, affine)

    small = [name for name in ORDER if regions[name]["below_uncertainty"]]
    if small:
        warn("below_uncertainty",
             "Değişim ölçüm belirsizliğinin altında: "
             + ", ".join(f"{REGION_TEXT[n]} (sınır {tr_volume(limits[n])} cm³)" for n in small)
             + ". Bu kadar fark, hiç değişmemiş bir tümörde de yalnızca kenar çiziminden çıkabilir. "
               "\"Değişmedi\" anlamına da gelmez; görüntü üzerinde kontrol et.")
    shifted = [n for n in ORDER if limits[n] > 0 and not regions[n]["below_uncertainty"]
               and abs(regions[n]["later_cm3"] - regions[n]["earlier_cm3"]) <= limits[n]]
    if shifted:
        warn("net_change_small",
             "Toplam hacim farkı belirsizliğin altında, ama işaretli yer değişmiş: " + ", ".join(REGION_TEXT[n] for n in shifted)
             + ". Büyüyen ve küçülen kısımlar toplamda birbirini kısmen dengeliyor; yüzdeye değil haritaya bak.")
    if any(limits[n] > 0 and not regions[n]["below_uncertainty"] for n in ORDER):
        warn("mask_variation",
             "Sınırın üstündeki bir fark da kesin değildir: model aynı başı farklı parlaklıkta bir çekimde bazen belirgin biçimde "
             "farklı işaretliyor. Her iki çekimin maskesini görüntü üzerinde kontrol et.")
    if found.quality < GOOD_QUALITY:
        warn("weak_alignment", "Hizalama zayıf (beyin iki çekim arasında yer değiştirmiş ya da görüntüler çok farklı olabilir); "
                               "harita birkaç milimetre kaymış olabilir.")
    if max(outside.values()) >= MIN_LESION_CM3:
        warn("outside_view",
             f"Tümörün bir kısmı diğer çekimde görünmüyor (önceki {tr_volume(outside['earlier'])} cm³, yeni "
             f"{tr_volume(outside['later'])} cm³). Bu kısım büyüme ya da küçülme sayılmadı.")
    if not (old.brain_known and new.brain_known):
        warn("brain_unknown", "Beyin maskesi verilmedi; hizalama bütün baş üzerinden yapıldı ve daha az kesin olabilir.")
    if max(spacing.max(), voxel_sizes(old.volume.affine).max()) > 2.0:
        warn("thick_slices", "Çekimlerden birinin kesitleri kalın; değişimin yeri ve hacmi daha az kesin.")

    for name, file in FILES.items():
        a, b = carried[_CHANNEL[name]], new.regions[_CHANNEL[name]]
        volume = np.zeros(shape, dtype=np.uint8)
        volume[a & b], volume[b & ~a & ~unseen], volume[a & ~b & ~unseen] = STAYED, NEW, GONE
        _save(volume, new.stored_affine, out / file)
    aligned = resample(old.volume.image, old.volume.affine, found.matrix, shape, affine)
    _save(aligned.astype(np.float32), new.stored_affine, out / ALIGNED_FILE)
    result["files"] = [*FILES.values(), ALIGNED_FILE]
    return result
