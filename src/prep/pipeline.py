"""Raw scans of one visit -> aligned, skull-stripped, 1 mm images for the tumour model.

    prepared = prepare({"t1ce": series_or_nifti_path, "flair": ..., ...}, "out")
    ... run the model on prepared.images, giving mask.nii.gz ...
    to_native("mask.nii.gz", prepared, "mask_on_the_original_scan.nii.gz")

Steps: read, find the brain on one reference scan, align the others to it,
put everything on one 1 mm grid with a single interpolation, set everything
outside the brain to exactly 0 (the model's normalisation skips zeros).

The grid keeps the reference scan's own axes, only reordered to the training
layout (LPS). No atlas is needed: see docs/HAZIRLIK_HATTI.md for the measurement.
"""

from __future__ import annotations

import json
import logging
import time
from collections.abc import Callable, Mapping
from dataclasses import asdict, dataclass, field
from pathlib import Path

import nibabel as nib
import numpy as np
import SimpleITK as sitk
from scipy import ndimage

from src.prep.dicom import MAX_SERIES_VOXELS, Series, load_volume
from src.prep.errors import PrepError
from src.prep.register import Registration, register
from src.prep.series import NAMES, ROLES
from src.prep.skullstrip import PLAUSIBLE_CM3, find_brain, on_grid

logger = logging.getLogger(__name__)

SPACING_MM = 1.0
MARGIN_MM = 8.0                      # empty border around the brain on the prepared grid
THIN_MM, THICK_MM = 1.6, 3.5         # slice distance: good enough as reference / worth a warning
FULL_COVERAGE = 0.97                 # share of the brain a scan must show to raise no warning
# Brain area on the outermost slice of the reference above which the scan was cut off. In nine real patients it was 0 on
# every reference and at most 9 cm2 on any other scan; the two cuts tried in one of them gave 55 and 179 cm2.
CUT_AREA_CM2 = 15.0

# Order in which a scan is preferred as the reference: BraTS was aligned to T1ce.
_REFERENCE_ORDER = ("t1ce", "t1", "flair", "t2")
_FLIP = np.diag([-1.0, -1.0, 1.0, 1.0])       # NIfTI world (RAS) <-> DICOM / SimpleITK world (LPS)

Progress = Callable[[str, int, int], None]


@dataclass
class Prepared:
    """Result of :func:`prepare`. Holds no patient identity; ``save`` writes it as JSON next to the images.

    ``transforms[role]``: 4x4 matrix, point on the prepared grid -> point in the
    source scan, both in NIfTI millimetres. ``grids[role]``: shape and affine of
    the source scan. ``native_reference`` is the source scan the mask goes back to.
    """

    images: dict[str, str]
    brain_mask: str | None
    native_reference: str
    reference_role: str
    transforms: dict[str, list[list[float]]]
    grids: dict[str, dict]
    steps: list[dict] = field(default_factory=list)
    warnings: list[dict] = field(default_factory=list)
    unchanged: bool = False              # the input was already prepared and is used as it is

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(asdict(self), indent=2, ensure_ascii=False), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "Prepared":
        return cls(**json.loads(Path(path).read_text(encoding="utf-8")))


# ---- reading --------------------------------------------------------------------------------
@dataclass
class _Scan:
    image: sitk.Image
    affine: np.ndarray
    source: Path | None              # the file, when the input was NIfTI
    grid: dict                       # shape and affine as stored in the source
    stripped: bool = False
    placed: bool = True              # False: a NIfTI that does not say how the head lies in it


def to_sitk(data: np.ndarray, affine: np.ndarray) -> sitk.Image:
    """NIfTI-style voxels [i, j, k] and affine (RAS) -> SimpleITK image."""
    lps = _FLIP @ np.asarray(affine, dtype=float)
    spacing = np.linalg.norm(lps[:3, :3], axis=0)
    image = sitk.GetImageFromArray(np.ascontiguousarray(data.transpose(2, 1, 0)))
    image.SetSpacing(spacing.tolist())
    image.SetDirection((lps[:3, :3] / spacing).ravel().tolist())
    image.SetOrigin(lps[:3, 3].tolist())
    return image


def _affine_of(image: sitk.Image) -> np.ndarray:
    affine = np.eye(4)
    affine[:3, :3] = np.array(image.GetDirection()).reshape(3, 3) * np.array(image.GetSpacing())
    affine[:3, 3] = image.GetOrigin()
    return _FLIP @ affine


def _voxels(image: sitk.Image) -> np.ndarray:
    return sitk.GetArrayFromImage(image).transpose(2, 1, 0)


NO_ORIENTATION = ("dosyada hastanın yönü yazmıyor (NIfTI sform ve qform kodu 0). Sağ ve sol yalnızca varsayıldı; "
                  "tarafı ve hizalamayı özgün çekimle doğrula.")


def _read_nifti(path: Path, name: str) -> tuple[np.ndarray, np.ndarray, bool]:
    try:
        file = nib.load(str(path))
        shape = file.shape[:3] if len(file.shape) == 4 and file.shape[3] == 1 else file.shape
        if len(shape) != 3:
            raise PrepError("not_3d", f"{name} dosyası 3 boyutlu bir hacim değil (boyut: {file.shape}).")
        # The header is checked before the voxels are unpacked into memory.
        if min(shape) < 1 or np.prod([float(n) for n in shape]) > MAX_SERIES_VOXELS:
            raise PrepError("too_large", f"{name} dosyasının boyutu kabul edilmiyor ({shape}).")
        data = np.asanyarray(file.dataobj).reshape(shape).astype(np.float32)
        affine = np.asarray(file.affine, dtype=float)
        placed = int(file.header["qform_code"]) > 0 or int(file.header["sform_code"]) > 0
    except PrepError:
        raise
    except Exception as exc:       # nibabel, zlib and numpy each raise their own errors for a broken file
        logger.info("Cannot read a NIfTI file: %s", type(exc).__name__)
        raise PrepError("unreadable", f"{name} dosyası okunamadı (bozuk ya da NIfTI değil).") from None
    if not np.isfinite(data).all():
        raise PrepError("not_finite", f"{name} dosyasında geçersiz (NaN ya da sonsuz) voksel değeri var.")
    size = np.linalg.norm(affine[:3, :3], axis=0)
    if not np.isfinite(affine).all() or not (size > 0.05).all() or not (size < 20).all() \
            or abs(np.linalg.det(affine[:3, :3] / size)) < 0.5:
        raise PrepError("bad_affine", f"{name} dosyasının konum bilgisi (affine) bozuk.")
    return data, affine, placed


def _square(data: np.ndarray, affine: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """SimpleITK needs right-angled axes; a sheared NIfTI is resampled onto the closest right-angled grid."""
    size = np.linalg.norm(affine[:3, :3], axis=0)
    axes = affine[:3, :3] / size
    if np.abs(axes.T @ axes - np.eye(3)).max() < 1e-3:
        return data, affine
    u, _, v = np.linalg.svd(axes)
    straight = np.eye(4)
    straight[:3, :3] = (u @ v) * size
    centre = (np.array(data.shape) - 1) / 2
    straight[:3, 3] = affine[:3, :3] @ centre + affine[:3, 3] - straight[:3, :3] @ centre
    to_old = np.linalg.solve(affine, straight)
    return ndimage.affine_transform(data, to_old[:3, :3], to_old[:3, 3], order=1, cval=0.0), straight


def _read(source, role: str) -> _Scan:
    name = NAMES[role]
    if isinstance(source, Series):
        data, affine = load_volume(source)
        path, placed = None, True
        grid = {"shape": list(data.shape), "affine": affine.tolist()}
    else:
        path = Path(source)
        data, affine, placed = _read_nifti(path, name)
        grid = {"shape": list(data.shape), "affine": affine.tolist()}
        data, affine = _square(data, affine)
    if data.max() <= data.min():
        raise PrepError("flat_image", f"{name} görüntüsü boş (tek değer).")
    return _Scan(to_sitk(data, affine), affine, path, grid, _looks_stripped(data, affine), placed)


def _looks_stripped(data: np.ndarray, affine: np.ndarray) -> bool:
    """True when everything but a brain-sized region is exactly 0.

    A whole head whose air was set to 0 also has many zeros, but it is about
    three times as large as a brain.
    """
    voxel_cm3 = abs(float(np.linalg.det(affine[:3, :3]))) / 1000.0
    volume = float(np.count_nonzero(data)) * voxel_cm3
    border = np.concatenate([data[[0, -1]].ravel(), data[:, [0, -1]].ravel()])
    return PLAUSIBLE_CM3[0] <= volume <= PLAUSIBLE_CM3[1] and np.count_nonzero(border) < 0.02 * border.size


def _already_prepared(scans: Mapping[str, _Scan]) -> bool:
    """The BraTS layout: files on one 1 mm grid, skull removed, the same brain region in each."""
    first = next(iter(scans.values()))
    shape = first.image.GetSize()
    if any(s.source is None or not s.stripped or s.image.GetSize() != shape
           or not np.allclose(s.affine, first.affine, atol=1e-3)
           or not np.allclose(s.image.GetSpacing(), 1.0, atol=0.01) for s in scans.values()):
        return False
    brains = [sitk.GetArrayViewFromImage(s.image) != 0 for s in scans.values()]
    return all(2.0 * np.count_nonzero(b & brains[0]) > 0.9 * (np.count_nonzero(b) + np.count_nonzero(brains[0]))
               for b in brains[1:])


# ---- the pipeline ------------------------------------------------------------------------------
def _through_plane(scan: _Scan) -> float:
    return max(scan.image.GetSpacing())


def _pick_reference(scans: Mapping[str, _Scan]) -> str:
    """T1ce when present; but never a thick-slice scan when a thin one exists."""
    order = [role for role in _REFERENCE_ORDER if role in scans]
    thin = [role for role in order if _through_plane(scans[role]) <= THIN_MM]
    return order[0] if not thin or _through_plane(scans[order[0]]) <= 2 * THIN_MM else thin[0]


def _prepared_grid(reference: sitk.Image, mask: sitk.Image) -> sitk.Image:
    """An empty 1 mm image around the brain, along the reference's axes in LPS order."""
    direction = np.array(reference.GetDirection()).reshape(3, 3)
    ornt = nib.orientations.io_orientation(nib.affines.from_matvec(direction))   # which patient axis each image axis is closest to
    axes = np.zeros((3, 3))
    for image_axis, (patient_axis, sign) in enumerate(ornt):
        axes[:, int(patient_axis)] = sign * direction[:, image_axis]
    index = np.argwhere(sitk.GetArrayViewFromImage(mask))[:, ::-1]
    low, high = index.min(axis=0), index.max(axis=0)
    corners = np.array([mask.TransformIndexToPhysicalPoint([int((low, high)[c >> a & 1][a]) for a in range(3)])
                        for c in range(8)]) @ axes
    start = corners.min(axis=0) - MARGIN_MM
    size = np.ceil((corners.max(axis=0) + MARGIN_MM - start) / SPACING_MM).astype(int) + 1
    grid = sitk.Image(size.tolist(), sitk.sitkUInt8)
    grid.SetSpacing([SPACING_MM] * 3)
    grid.SetDirection(axes.ravel().tolist())
    grid.SetOrigin((axes @ start).tolist())
    return grid


def _resample(image: sitk.Image, grid: sitk.Image, transform: sitk.Transform) -> np.ndarray:
    """Linear interpolation; directions finer than the grid are smoothed first so that no detail aliases."""
    sigma = [0.42 * SPACING_MM if s < 0.75 * SPACING_MM else 0.0 for s in image.GetSpacing()]
    for axis, value in enumerate(sigma):
        if value and image.GetSize()[axis] >= 4:
            image = sitk.RecursiveGaussian(image, value, direction=axis)
    return _voxels(sitk.Resample(image, grid, transform, sitk.sitkLinear, 0.0, sitk.sitkFloat32))


def _matrix(transform: sitk.Transform) -> np.ndarray:
    """4x4 matrix in NIfTI millimetres of a rigid SimpleITK transform."""
    origin = np.array(transform.TransformPoint((0.0, 0.0, 0.0)))
    matrix = np.eye(4)
    for axis in range(3):
        matrix[:3, axis] = np.array(transform.TransformPoint(np.eye(3)[axis].tolist())) - origin
    matrix[:3, 3] = origin
    return _FLIP @ matrix @ _FLIP


def _save(data: np.ndarray, affine: np.ndarray, path: Path) -> str:
    nib.save(nib.Nifti1Image(data, affine), str(path))
    return str(path)


def _check_inputs(inputs: Mapping[str, object]) -> None:
    unknown = set(inputs) - set(ROLES)
    if unknown:
        raise PrepError("unknown_role", f"Bilinmeyen çekim türü: {', '.join(sorted(unknown))}.")
    if not inputs:
        raise PrepError("no_input", "En az bir çekim seçilmeli.")
    series = [s for s in inputs.values() if isinstance(s, Series)]
    if len({s.subject for s in series}) > 1:
        raise PrepError("patients_differ", "Seçilen seriler farklı hastalara ait görünüyor; birlikte hazırlanamaz.")
    if len({s.slices for s in series}) < len(series):
        raise PrepError("same_series", "Aynı seri birden çok çekim türü için seçilmiş.")


def prepare(inputs: Mapping[str, str | Path | Series], out_dir: str | Path, progress: Progress | None = None) -> Prepared:
    """Prepare the scans of one visit. ``inputs`` maps "flair", "t1", "t1ce", "t2" to a NIfTI path or a Series.

    Missing roles are allowed. A scan that cannot be aligned is left out and
    reported in ``warnings`` (code ``registration_failed``) instead of being
    used crookedly. Input that is already prepared is passed through untouched.
    ``progress(step, done, total)`` is called with "read", "brain", "align", "write".
    """
    _check_inputs(inputs)
    report = progress or (lambda step, done, total: None)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    roles = [role for role in ROLES if inputs.get(role) is not None]
    total = 2 * len(roles) + 2
    steps: list[dict] = []
    warnings: list[dict] = []
    clock = time.perf_counter()

    def step(code: str, message: str, **facts) -> None:
        nonlocal clock
        now = time.perf_counter()
        steps.append({"code": code, "message": message, "seconds": round(now - clock, 1), **facts})
        clock = now

    def warn(code: str, message: str, role: str | None = None) -> None:
        warnings.append({"code": code, "message": message, **({"role": role} if role else {})})

    dates = {s.study_date for s in inputs.values() if isinstance(s, Series) and s.study_date}
    if len(dates) > 1:
        warn("dates_differ", "Seçilen seriler farklı günlerde çekilmiş; tümör bu arada değişmiş olabilir.")

    # 1. Read.
    scans: dict[str, _Scan] = {}
    for done, role in enumerate(roles):
        report("read", done, total)
        scans[role] = _read(inputs[role], role)
        source = inputs[role]
        if isinstance(source, Series):
            for w in source.warnings:
                warn(w["code"], f"{NAMES[role]}: {w['message']}", role)
        elif not scans[role].placed:
            warn("no_orientation", f"{NAMES[role]}: {NO_ORIENTATION}", role)
        spacing = tuple(round(float(s), 2) for s in scans[role].image.GetSpacing())
        step("read", f"{NAMES[role]} okundu.", role=role, spacing_mm=list(spacing))
        if max(spacing) > THICK_MM:
            thickness = f"{max(spacing):.1f}".replace(".", ",")
            warn("thick_slices", f"{NAMES[role]}: kesit aralığı {thickness} mm. Kesitler arası tahmin edilir; "
                                 "küçük odaklar kaçabilir, hacim daha belirsizdir.", role)
    grids = {role: s.grid for role, s in scans.items()}

    if _already_prepared(scans):
        reference = _pick_reference(scans)
        step("unchanged", "Girdi zaten hazır (hizalı, kafatası ayrılmış, 1 mm); değiştirilmeden kullanılıyor.")
        return Prepared({r: str(inputs[r]) for r in roles}, None, str(inputs[reference]), reference,
                        {r: np.eye(4).tolist() for r in roles}, grids, steps, warnings, unchanged=True)

    # 2. The brain, on the reference scan.
    report("brain", len(roles), total)
    reference = _pick_reference(scans)
    fixed = scans[reference].image
    if scans[reference].stripped:
        found = ndimage.binary_fill_holes(sitk.GetArrayViewFromImage(fixed) != 0)
        brain = sitk.GetImageFromArray(found.astype(np.float32))
        brain.CopyInformation(fixed)
        step("brain", "Kafatası zaten ayrılmış; beyin maskesi görüntünün kendisinden alındı.", role=reference)
    else:
        brain = find_brain(fixed)
        volume = float(sitk.GetArrayViewFromImage(brain).sum()) * float(np.prod(brain.GetSpacing())) / 1000.0
        step("brain", "Beyin kafatasından ayrıldı.", role=reference, brain_cm3=round(volume))

    mask = on_grid(brain, fixed)
    cut = _cut_area_cm2(mask)
    if cut > CUT_AREA_CM2:
        # The others are measured against this brain, so nothing later would notice.
        warn("partial_coverage", f"{NAMES[reference]} beynin tamamını göstermiyor (kenar kesitte hâlâ {cut:.0f} cm² beyin var); "
                                 "görünmeyen bölge ölçülmez, hacim eksik olabilir.", reference)

    # 3. Align the others to it.
    aligned: dict[str, Registration] = {}
    for role in (r for r in roles if r != reference):
        report("align", len(roles) + 1 + len(aligned), total)
        result = register(fixed, scans[role].image, mask)
        aligned[role] = result
        step("align", f"{NAMES[role]}, {NAMES[reference]} üzerine hizalandı." if result.ok
             else f"{NAMES[role]} hizalanamadı.", role=role, ok=result.ok,
             quality=round(result.quality, 3), sharpness=round(result.sharpness, 3),
             spread_mm=round(result.spread_mm, 2) if np.isfinite(result.spread_mm) else None,
             rotation_deg=round(result.rotation_deg, 2), shift_mm=round(result.shift_mm, 2))
        if not result.ok:
            warn("registration_failed", f"{NAMES[role]} kullanılmadı: {result.reason}", role)

    # 4. One grid, one interpolation, zero outside the brain.
    report("write", total - 1, total)
    grid = _prepared_grid(fixed, mask)
    affine = _affine_of(grid)
    inside = _voxels(on_grid(brain, grid)) > 0
    images, transforms = {}, {}
    for role in roles:
        if role in aligned and not aligned[role].ok:
            continue
        transform = aligned[role].transform if role in aligned else sitk.Transform(3, sitk.sitkIdentity)
        source = scans[role].image
        data = _resample(source, grid, transform)
        seen = _field_of_view(source, grid, transform)
        coverage = float(np.count_nonzero(seen & inside)) / max(int(inside.sum()), 1)
        if coverage < FULL_COVERAGE and not (role == reference and cut > CUT_AREA_CM2):
            warn("partial_coverage", f"{NAMES[role]} beynin yalnızca %{coverage * 100:.0f} kadarını gösteriyor; "
                                     "görünmeyen bölgede sonuç eksik olur.", role)
        data[~inside] = 0.0
        images[role] = _save(data.astype(np.float32), affine, out / f"{role}.nii.gz")
        transforms[role] = _matrix(transform).tolist()
    mask_path = _save(inside.astype(np.uint8), affine, out / "brain_mask.nii.gz")
    native = str(scans[reference].source) if scans[reference].source else _save(
        _voxels(fixed).astype(np.float32), scans[reference].affine, out / "native_reference.nii.gz")
    step("write", "1 mm ızgaraya yazıldı; beyin dışı sıfırlandı.", shape=list(inside.shape))
    report("write", total, total)
    return Prepared(images, mask_path, native, reference, transforms, grids, steps, warnings)


def _cut_area_cm2(mask: sitk.Image) -> float:
    """The largest area of brain on one of the six faces of the scan."""
    inside, spacing = _voxels(mask) > 0, np.array(mask.GetSpacing())
    return max(float(np.count_nonzero(inside.take(end, axis))) * float(np.prod(np.delete(spacing, axis))) / 100.0
               for axis in range(3) for end in (0, -1))


def _field_of_view(source: sitk.Image, grid: sitk.Image, transform: sitk.Transform) -> np.ndarray:
    ones = sitk.Image(source.GetSize(), sitk.sitkUInt8) + 1
    ones.CopyInformation(source)
    return _voxels(sitk.Resample(ones, grid, transform, sitk.sitkNearestNeighbor, 0)) > 0


def likeness(series: Series, prepared_image: str | Path) -> float:
    """Is ``prepared_image`` what prepare() made of ``series`` (as the reference scan)? 1 = yes, lower = another scan.

    The step is simply repeated and the grey values correlated inside the brain. Position alone cannot tell apart the
    scans before and after contrast, which often lie on the same grid, nor two patients scanned with one protocol.
    """
    stored = nib.load(str(prepared_image), mmap=False)
    values = np.asarray(stored.dataobj, dtype=np.float32)
    data, affine = load_volume(series)
    grid = to_sitk(np.zeros(values.shape, dtype=np.uint8), stored.affine)
    again = _resample(to_sitk(data, affine), grid, sitk.Transform(3, sitk.sitkIdentity))
    inside = values != 0
    if inside.sum() < 1000 or again[inside].std() == 0 or values[inside].std() == 0:
        return 0.0
    return float(np.corrcoef(values[inside], again[inside])[0, 1])


def to_native(mask_path: str | Path, prepared: Prepared, out_path: str | Path, role: str | None = None) -> str:
    """Bring a label mask from the prepared grid back to a source scan (default: the reference). Nearest neighbour."""
    role = role or prepared.reference_role
    if role not in prepared.transforms:
        raise PrepError("unknown_role", f"{NAMES.get(role, role)} için hizalama yok; maske geri taşınamaz.")
    mask = nib.load(str(mask_path))
    labels = np.asarray(mask.dataobj)
    shape, affine = tuple(prepared.grids[role]["shape"]), np.array(prepared.grids[role]["affine"])
    if labels.ndim != 3:
        raise PrepError("not_3d", "Maske 3 boyutlu değil.")
    # native voxel -> native mm -> prepared mm -> prepared voxel
    to_mask = np.linalg.inv(mask.affine) @ np.linalg.inv(np.array(prepared.transforms[role])) @ affine
    if shape == labels.shape and np.allclose(to_mask, np.eye(4), atol=1e-4):
        native = labels
    else:
        native = ndimage.affine_transform(labels, to_mask[:3, :3], to_mask[:3, 3], output_shape=shape, order=0,
                                          mode="constant", cval=0)
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    return _save(np.asarray(native, dtype=labels.dtype), affine, out)
