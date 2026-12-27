"""Read NIfTI files that came from outside, without trusting them.

A file is checked in this order, and each step only runs if the one before passed:
size on disk -> header (grid size, voxel type) -> amount of unpacked data -> voxels -> position (affine).
So a broken or hostile file is refused before it can fill the memory or the disk.
"""

from __future__ import annotations

import gzip
import zlib
from pathlib import Path
from typing import BinaryIO, NamedTuple

import nibabel as nib
import numpy as np

MAX_FILE_BYTES = 400 * 1024 * 1024      # per uploaded file; a BraTS volume is a few MB
MAX_AXIS = 512
MAX_VOXELS = 64_000_000                 # about 7 times a BraTS volume
SPARE_BYTES = 1024 * 1024               # room for header extensions after the declared voxels
CHUNK = 1024 * 1024
VOXEL_MM = (0.05, 50.0)                 # outside this range the position information is nonsense
# Two grids count as the same when no voxel lies further apart than this share of the smallest voxel side.
# 0.1 mm for 1 mm voxels: far too little to see or measure, yet far more than the rounding in file headers.
SAME_GRID_VOXELS = 0.1


class ScanError(ValueError):
    """The file cannot be used; the message is shown to the user."""


class Scan(NamedTuple):
    data: np.ndarray        # (H, W, D), int8/16, uint8/16 or float32
    affine: np.ndarray      # voxel index -> scanner millimetres
    placed: bool = True     # False: the file does not say how the head lies in it, so left and right are a guess


def copy_limited(source: BinaryIO, target: Path, label: str) -> None:
    """Copy an upload to disk piece by piece (never the whole file in memory)."""
    written = 0
    with open(target, "wb") as out:
        while chunk := source.read(CHUNK):
            written += len(chunk)
            if written > MAX_FILE_BYTES:
                raise ScanError(f"{label} dosyası çok büyük (en fazla {MAX_FILE_BYTES // 1024**2} MB).")
            out.write(chunk)


def _header_of(head: bytes):
    """The NIfTI-1 or NIfTI-2 header at the start of a file, or None. Voxels must follow soon after it.

    Between the two lie "extensions", which nibabel reads whole: a small .gz could claim 2 GB of them.
    """
    header = None
    for kind, size, magic in ((nib.Nifti1Header, 348, b"n+1"), (nib.Nifti2Header, 540, b"n+2")):
        try:
            # Files with magic "ni1" keep their voxels in a second file that we do not have.
            if len(head) >= size and kind(head[:size], check=False)["magic"].item().startswith(magic):
                header = kind(head[:size])
                header.get_data_shape(), header.get_data_dtype()        # raise when they are nonsense
                offset = int(header["vox_offset"])
                break
        except Exception:           # nibabel raises many different types on a bad header
            header = None
    return header if header is not None and size <= offset <= size + SPARE_BYTES else None


def is_sound_nifti(path: Path) -> bool:
    """May nibabel open this file? Reads the first bytes only."""
    with open(path, "rb") as probe:
        packed = probe.read(2) == b"\x1f\x8b"
    with gzip.open(path, "rb") if packed else open(path, "rb") as stream:
        return _header_of(stream.read(540)) is not None


def has_orientation(header) -> bool:
    """False when both position codes are 0 ("unknown"); nibabel then assumes a direction."""
    return int(header["qform_code"]) > 0 or int(header["sform_code"]) > 0


def is_complete(path: Path) -> bool:
    """Is every voxel the header promises really in the file? Unpacks a .gz once, without keeping anything."""
    with open(path, "rb") as probe:
        packed = probe.read(2) == b"\x1f\x8b"
    try:
        with gzip.open(path, "rb") if packed else open(path, "rb") as stream:
            header = _header_of(stream.read(540))
            if header is None:
                return False
            needed = int(header["vox_offset"]) + \
                int(np.prod([float(n) for n in header.get_data_shape()])) * header.get_data_dtype().itemsize
            stream.seek(0)
            total = 0
            while total <= needed and (chunk := stream.read(CHUNK)):
                total += len(chunk)
    except (EOFError, zlib.error, gzip.BadGzipFile):
        return False
    return total >= needed


def _parse_header(head: bytes, label: str):
    """The header, checked for a grid we are willing to load."""
    header = _header_of(head)
    if header is None:
        raise ScanError(f"{label} dosyası okunamadı. NIfTI (.nii ya da .nii.gz) olmalı.")

    shape, dtype = header.get_data_shape(), header.get_data_dtype()
    if len(shape) < 3 or any(n != 1 for n in shape[3:]) or min(shape) < 1:
        raise ScanError(f"{label} dosyası 3 boyutlu bir hacim değil (boyut: {tuple(map(int, shape))}).")
    if max(shape) > MAX_AXIS or np.prod([int(n) for n in shape]) > MAX_VOXELS:
        raise ScanError(f"{label} hacmi çok büyük (boyut: {tuple(map(int, shape))}). "
                        f"Her eksen en fazla {MAX_AXIS}, toplam en fazla {MAX_VOXELS // 10**6} milyon voksel olabilir.")
    if dtype.kind not in "iuf":
        raise ScanError(f"{label} dosyası gri tonlu bir MR hacmi değil (veri tipi: {dtype}).")
    return header


def _unpack(source: Path, target: Path, label: str) -> None:
    """Write the uncompressed file to ``target``, stopping as soon as it is larger than its header says."""
    with open(source, "rb") as probe:
        packed = probe.read(2) == b"\x1f\x8b"       # trust the content, not the file name
    with (gzip.open(source, "rb") if packed else open(source, "rb")) as stream, open(target, "wb") as out:
        try:
            head = stream.read(540)
            header = _parse_header(head, label)
            shape = header.get_data_shape()
            needed = int(header["vox_offset"]) + int(np.prod([int(n) for n in shape])) * header.get_data_dtype().itemsize
            total = len(head)
            out.write(head)
            while chunk := stream.read(CHUNK):
                total += len(chunk)
                if total > needed + SPARE_BYTES:
                    raise ScanError(f"{label} dosyası bozuk: içindeki veri başlığında yazandan büyük.")
                out.write(chunk)
        except (EOFError, zlib.error, gzip.BadGzipFile) as exc:
            raise ScanError(f"{label} dosyası okunamadı: sıkıştırılmış veri eksik ya da bozuk.") from exc
    if total < needed:
        raise ScanError(f"{label} dosyası okunamadı: dosya eksik (yarım inmiş olabilir).")


def _check_affine(affine: np.ndarray, label: str) -> None:
    ok = np.isfinite(affine).all()
    if ok:
        spacing = nib.affines.voxel_sizes(affine)
        ok = VOXEL_MM[0] <= spacing.min() and spacing.max() <= VOXEL_MM[1]
        # Directions must be independent, otherwise the volume is flat and left/right is undefined.
        ok = ok and abs(np.linalg.det(affine[:3, :3] / spacing)) > 1e-3 and None not in nib.aff2axcodes(affine)
    if not ok:
        raise ScanError(f"{label} dosyasının konum bilgisi (affine) bozuk; ölçüm yapılamaz.")


def read_scan(path: Path, label: str) -> Scan:
    """Load an untrusted NIfTI file, or raise ScanError with a message for the user."""
    path = Path(path)
    plain = path.with_name(path.name + ".acik.nii")
    try:
        _unpack(path, plain, label)
        try:
            # mmap=False: a memory map would keep the file open, and Windows refuses to delete open files.
            image = nib.load(plain, mmap=False)
            data = np.asanyarray(image.dataobj)
            affine = np.asarray(image.affine, dtype=np.float64)
            placed = has_orientation(image.header)
        except OSError as exc:
            if exc.errno is not None:       # a real disk error, not nibabel's "file is too short"
                raise
            raise ScanError(f"{label} dosyası okunamadı.") from exc
        except Exception as exc:  # noqa: BLE001 - whatever nibabel trips over, the file is unusable
            raise ScanError(f"{label} dosyası okunamadı.") from exc
    finally:
        plain.unlink(missing_ok=True)

    _check_affine(affine, label)
    data = data.reshape(data.shape[:3])     # (H, W, D, 1) -> (H, W, D)
    if data.dtype.kind not in "iu" or data.dtype.itemsize > 2:
        # float32 is what the model computes with; an overflow becomes inf, which input_problem refuses.
        with np.errstate(over="ignore"):
            data = data.astype(np.float32)
    return Scan(data.astype(data.dtype.newbyteorder("=")), affine, placed)


def same_grid(a: np.ndarray, b: np.ndarray, shape: tuple[int, ...]) -> bool:
    """Do two affines put a volume of this shape in the same place?

    Compared at the eight corners, in millimetres. Comparing the matrices number by number would miss a small
    difference in voxel size: 1.009 instead of 1.000 mm looks harmless but is 2 mm at the far end of 240 voxels.
    The corners are enough, because between them the distance can only be smaller.
    """
    corners = np.array(np.meshgrid(*[(0, n - 1) for n in shape[:3]], indexing="ij")).reshape(3, -1).T
    apart = np.linalg.norm(nib.affines.apply_affine(a, corners) - nib.affines.apply_affine(b, corners), axis=1)
    smallest_side = min(nib.affines.voxel_sizes(a).min(), nib.affines.voxel_sizes(b).min())
    return bool(apart.max() <= SAME_GRID_VOXELS * smallest_side)


def clean_image(scan: Scan) -> nib.Nifti1Image:
    """The scan with a brand-new header.

    The free-text fields of a NIfTI header (descrip, db_name, aux_file, intent_name, extensions) often carry
    the patient's name from the hospital export. We keep only voxels and position, so they are never stored.
    """
    image = nib.Nifti1Image(scan.data, scan.affine)
    image.header.set_xyzt_units("mm")
    return image


def onto_grid(scan: Scan, shape: tuple[int, ...], affine: np.ndarray) -> np.ndarray:
    """``scan``'s voxels in the axis order and direction of the grid (shape, affine).

    Viewers may save a drawing turned to another orientation (e.g. RAS while the scan is LPS). Flipping and
    swapping axes is lossless, so that is allowed; anything that would need resampling is refused.
    """
    turn = nib.orientations.ornt_transform(nib.io_orientation(scan.affine), nib.io_orientation(affine))
    data = nib.orientations.apply_orientation(scan.data, turn)
    turned = scan.affine @ nib.orientations.inv_ornt_aff(turn, scan.data.shape)
    if data.shape != tuple(shape) or not same_grid(turned, affine, shape):
        raise ScanError("Düzeltme maskesi bu vakanın görüntüsüyle aynı ızgarada değil (boyut ya da konum farklı).")
    return data
