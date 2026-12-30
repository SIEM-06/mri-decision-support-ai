"""Bring the version 4 patients together in one folder that ``find_cases`` can read.

    python -m src.brats.v4_data fetch --split split.json --out gli                  # BraTS 2023 GLI from Hugging Face
    python -m src.brats.v4_data join --split split.json --inputs A B --out data     # links only, copies nothing

``fetch`` checks the size and SHA-256 of every file and can be repeated after an interruption. ``join`` looks for the
files of every patient in the split below the input folders and stops if one is missing or found twice.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from src.brats.data import load_split

log = logging.getLogger(__name__)

# The copy of the data set and the exact version of it. CC BY 4.0.
DATASET = "MedOtter/brats2023-gli-dataset"
REVISION = "b032d353a3e80911a5f850bc54e6fb575298a354"
GLI_FILES = ("t2f", "t1n", "t1c", "t2w", "seg")
UTSW_FILES = ("flair", "t1", "t1ce", "t2", "seg")


def file_names(case_id: str) -> list[str]:
    """The five files of a patient, whichever of the two data sets it comes from."""
    if case_id.startswith("BraTS-GLI-"):
        return [f"{case_id}-{kind}.nii.gz" for kind in GLI_FILES]
    return [f"{case_id}_{kind}.nii.gz" for kind in UTSW_FILES]


def _open(url: str, attempts: int = 9):
    for attempt in range(attempts):
        try:
            return urllib.request.urlopen(url, timeout=60)
        except urllib.error.HTTPError as exc:
            if attempt == attempts - 1 or exc.code not in (429, 500, 502, 503, 504):
                raise
            time.sleep(45 if exc.code == 429 else 2 ** min(attempt, 4))     # 429: the site asks us to slow down
    raise AssertionError("unreachable")


def _index() -> dict[str, dict]:
    """File name -> its entry (path, size, SHA-256) in the published data set."""
    url, found = f"https://huggingface.co/api/datasets/{DATASET}/tree/{REVISION}?recursive=true&limit=1000", {}
    while url:
        with _open(url) as reply:
            found.update({e["path"].rsplit("/", 1)[-1]: e for e in json.load(reply) if e["type"] == "file"})
            following = reply.headers.get("Link") or ""
        url = following.split("<")[1].split(">")[0] if 'rel="next"' in following else None
    return found


def _fetch_one(name: str, entry: dict, out: Path) -> None:
    target = out / name.rsplit("-", 1)[0] / name
    if target.is_file() and target.stat().st_size == entry["size"]:
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_suffix(".part")
    for attempt in range(6):
        try:
            digest = hashlib.sha256()
            with _open(f"https://huggingface.co/datasets/{DATASET}/resolve/{REVISION}/{entry['path']}") as reply, open(partial, "wb") as fh:
                while block := reply.read(1 << 20):
                    digest.update(block)
                    fh.write(block)
            if digest.hexdigest() != entry["lfs"]["oid"]:
                raise OSError(f"{name}: checksum does not match")
            os.replace(partial, target)
            return
        except OSError as exc:          # also broken connections and URLError
            if attempt == 5:
                raise
            log.info("%s: %s, trying again", name, exc)
            time.sleep(2**attempt)


def fetch(split: dict[str, list[str]], out: str | Path, threads: int = 8) -> None:
    index = _index()
    names = [n for ids in split.values() for i in ids if i.startswith("BraTS-GLI-") for n in file_names(i)]
    absent = [n for n in names if n not in index]
    if absent:
        raise FileNotFoundError(f"{len(absent)} files are not in the data set, e.g. {absent[:3]}")
    log.info("%d files, %.1f GB", len(names), sum(index[n]["size"] for n in names) / 1e9)
    start = time.time()
    with ThreadPoolExecutor(threads) as pool:
        for done, _ in enumerate(pool.map(lambda n: _fetch_one(n, index[n], Path(out)), names), 1):
            if done % 250 == 0 or done == len(names):
                log.info("  %d/%d files | %.0f s", done, len(names), time.time() - start)


def join(split: dict[str, list[str]], inputs: list[str | Path], out: str | Path) -> int:
    """Link every file of every patient in the split into ``out/<patient>/``. Returns the number of patients."""
    wanted = {name: case for ids in split.values() for case in ids for name in file_names(case)}
    found: dict[str, Path] = {}
    for root in inputs:
        for folder, _, files in os.walk(root, followlinks=True):
            for name in files:
                if name in wanted:
                    if name in found:
                        raise ValueError(f"{name} was found twice: {found[name]} and {folder}")
                    found[name] = Path(folder, name).resolve()
    absent = sorted(set(wanted) - set(found))
    if absent:
        raise FileNotFoundError(f"{len(absent)} files are missing, e.g. {absent[:3]}")
    for name, source in found.items():
        link = Path(out) / wanted[name] / name
        link.parent.mkdir(parents=True, exist_ok=True)
        link.unlink(missing_ok=True)
        link.symlink_to(source)
    return len(set(wanted.values()))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("what", choices=["fetch", "join"])
    parser.add_argument("--split", required=True)
    parser.add_argument("--inputs", nargs="+", default=[])
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    split = load_split(args.split)
    if args.what == "fetch":
        fetch(split, args.out)
    else:
        log.info("%d patients in %s", join(split, args.inputs, args.out), args.out)


if __name__ == "__main__":
    main()
