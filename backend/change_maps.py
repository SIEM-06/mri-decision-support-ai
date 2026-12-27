"""Change maps between two finished cases: started on request, kept in the later case's folder.

    <later case>/degisim-<key>/kayit.json, change.nii.gz, change_et.nii.gz, earlier_aligned.nii.gz

The key is made from both cases and the version of both drawings. After a correction the key is another one, so an old
map can never be shown for a new drawing; the store also deletes the old maps then.
"""

from __future__ import annotations

import hashlib
import json
import re
import shutil
import tempfile
import threading
from pathlib import Path

from backend.cases import CHANGE_FOLDER, CHANGE_RECORD, UPLOADING, CaseBusy, CaseNotFound, CaseStore, explain, now
from backend.compare import compare_cases
from backend.effective import corrected_mask_file, measurement_source
from src.patience import patiently
from src.change.change import ALIGNED_FILE, FILES, ChangeError, Study, change_map

VOLUMES = (*FILES.values(), ALIGNED_FILE)
# The same kind of image on both dates matters most; T1ce was measured to work best (docs/DEGISIM_HARITASI.md).
_REFERENCES = ("t1ce", "t1", "flair", "t2")
_KEY = re.compile(r"[0-9a-f]{24}")
OUTDATED = "Hesap sürerken vakalardan biri silindi ya da çizimi değişti; harita kaydedilmedi. Yeniden başlat."


class ChangeNotFound(LookupError):
    """No map with this key, or it belongs to a drawing that no longer counts."""


def drawing_version(case: dict) -> str:
    """Names one drawing of one case; differs for every correction and for a case that was made again."""
    mask = corrected_mask_file(case) if measurement_source(case) == "corrected" else "seg"
    return f"{case['id']}/{mask}/{case.get('finished_at')}"


def key_of(earlier: dict, later: dict) -> str:
    return hashlib.sha256(f"{drawing_version(earlier)}>{drawing_version(later)}".encode()).hexdigest()[:24]


class ChangeMaps:
    def __init__(self, store: CaseStore):
        self.store = store
        self._lock = threading.Lock()
        # Running and failed jobs. Finished ones are on disk; after a restart a map is simply asked for again.
        self._jobs: dict[str, dict] = {}

    @staticmethod
    def _record(key: str, status: str, earlier: str, later: str, result: dict | None = None,
                error: str | None = None) -> dict:
        return {"key": key, "status": status, "earlier": earlier, "later": later, "result": result, "error": error}

    def _saved(self, key: str) -> tuple[dict, Path] | None:
        """The stored map with this key, if both of its cases still have the drawings it was made from.

        A folder that could only be deleted in part (Windows: a file was open) counts as gone and is made again.
        """
        for path in self.store.cases_dir.glob(f"*/{CHANGE_FOLDER}{key}/{CHANGE_RECORD}"):
            try:
                record = json.loads(path.read_text(encoding="utf-8"))
                cases = [self.store.get(record[side]) for side in ("earlier", "later")]
            except (OSError, ValueError, KeyError, TypeError):
                continue
            if record.get("status") == "done" and not all((path.parent / name).is_file() for name in VOLUMES):
                continue
            if all(c and c["status"] == "done" for c in cases) and key_of(*cases) == key and record["key"] == key:
                return record, path.parent
        return None

    def request(self, earlier_id: str, later_id: str) -> tuple[dict, bool]:
        """(the map's record, must the caller start ``run``?). Raises CompareError when the pair makes no sense."""
        cases = [self.store.get(i) for i in (earlier_id, later_id)]
        for case, case_id in zip(cases, (earlier_id, later_id)):
            if case is None:
                raise CaseNotFound(case_id)
        compare_cases(*cases)           # refuses unfinished cases, one case twice, and the wrong order
        key = key_of(*cases)
        with self._lock:
            job = self._jobs.get(key)
            if job and job["status"] == "running":
                return dict(job), False
            saved = self._saved(key)
            if saved:
                return saved[0], False
            self._jobs[key] = self._record(key, "running", earlier_id, later_id)
            return dict(self._jobs[key]), True

    def get(self, key: str) -> dict:
        if not _KEY.fullmatch(key):
            raise ChangeNotFound(key)
        with self._lock:
            if key in self._jobs:
                return dict(self._jobs[key])
        saved = self._saved(key)
        if saved is None:
            raise ChangeNotFound(key)
        return saved[0]

    def file(self, key: str, name: str) -> Path:
        saved = self._saved(key) if _KEY.fullmatch(key) and name in VOLUMES else None
        if saved is None or saved[0]["status"] != "done" or not (saved[1] / name).is_file():
            raise ChangeNotFound(key)
        return saved[1] / name

    def for_report(self, earlier: dict, later: dict) -> tuple[dict, Path] | None:
        """The finished (or refused) map of exactly these two drawings, for the PDF."""
        return self._saved(key_of(earlier, later))

    def run(self, key: str) -> None:
        """Make the map. Never raises: the outcome is on disk or in the job."""
        with self._lock:
            job = self._jobs[key]
        work = None
        try:
            with self.store.one_at_a_time():
                work = Path(tempfile.mkdtemp(dir=self.store.cases_dir, prefix=UPLOADING))
                record = self._make(job, work)
                self._keep(record, work)
            with self._lock:
                del self._jobs[key]
        except Exception as exc:  # noqa: BLE001 - every failure must reach the UI
            message = str(exc) if isinstance(exc, CaseBusy) else OUTDATED if isinstance(exc, CaseNotFound) else explain(exc)
            with self._lock:
                self._jobs[key] = job | {"status": "failed", "error": message}
        finally:
            if work:
                shutil.rmtree(work, ignore_errors=True)

    def _make(self, job: dict, work: Path) -> dict:
        folders = {side: self.store.case_dir(job[side]) for side in ("earlier", "later")}
        if None in folders.values():
            raise CaseNotFound(job["later"])
        role = next((m for m in _REFERENCES if all((f / f"{m}.nii.gz").is_file() for f in folders.values())), None)
        if role is None:
            raise CaseBusy("İki çekimde ortak bir sekans yok; değişim haritası çıkarılamaz.")
        # Copies: the user may delete or correct a case while this runs.
        studies, cases = {}, {}
        for side in ("earlier", "later"):
            image, mask = work / f"{side}.nii.gz", work / f"{side}_mask.nii.gz"
            cases[side] = self.store.snapshot(job[side], {f"{role}.nii.gz": image, "mask": mask})
            studies[side] = Study(image, mask)
        if key_of(cases["earlier"], cases["later"]) != job["key"]:
            raise CaseBusy(OUTDATED)

        out = work / "harita"
        out.mkdir()
        try:
            result = change_map(studies["earlier"], studies["later"], out)
        except ChangeError as exc:
            return job | {"status": "refused", "error": str(exc), "saved_at": now()}
        result["reference_role"] = role
        reason = result["reason"]
        return job | {"status": "refused" if reason else "done", "result": result,
                      "error": reason["message"] if reason else None, "saved_at": now()}

    def _keep(self, record: dict, work: Path) -> None:
        """Move the result into the later case in one step, unless one of the drawings changed meanwhile."""
        out = work / "harita"
        (out / CHANGE_RECORD).write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
        with self.store.unchanging():
            cases = [self.store.get(record[side]) for side in ("earlier", "later")]
            if not all(c and c["status"] == "done" for c in cases) or key_of(*cases) != record["key"]:
                raise CaseBusy(OUTDATED)
            target = self.store.case_dir(record["later"]) / f"{CHANGE_FOLDER}{record['key']}"
            if target.exists():
                shutil.rmtree(target)
            patiently(out.rename, target)
