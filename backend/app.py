"""HTTP API + static frontend.

    python -m backend            # then open http://127.0.0.1:8000

Everything runs on this machine; the server makes no outbound requests.
"""

from __future__ import annotations

import logging
import mimetypes
import tempfile
import threading
from collections.abc import Callable
from contextlib import ExitStack, asynccontextmanager
from pathlib import Path
from typing import BinaryIO, Literal

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict
from starlette.exceptions import HTTPException as StarletteHTTPException
from starlette.middleware.trustedhost import TrustedHostMiddleware

from backend import __version__
from backend.cases import DISK_FULL, VOLUME_NAMES, CaseBusy, CaseError, CaseNotFound, CaseStore, is_disk_full
from backend.change_maps import ChangeMaps, ChangeNotFound, drawing_version
from backend.compare import CompareError, compare_cases, order_pair
from backend.dicom_export import FORMATS, export_dicom
from backend.effective import corrected_mask_file
from backend.exports import export_case, timeline
from backend.folder_lock import CASES_DIR, cloud_service
from backend.imports import ImportNotFound, ImportStore, RawVolume, preview_png
from backend.interop import fhir
from backend.interop.common import InteropError
from backend.model_info import describe_model
from backend.preparation import RawScans
from backend.provenance import git_commit
from backend.report import build_report
from backend.sample import open_sample
from backend.scans import MAX_FILE_BYTES
from backend.security import ALLOWED_HOSTS, LocalOnlyMiddleware
from backend.uploads import receive_files, sort_files
from src.brats.data import MODALITIES
from src.brats.transforms import MODALITY_LABELS
from src.prep.errors import PrepError

logger = logging.getLogger(__name__)

ROOT = Path(__file__).resolve().parent.parent
FRONTEND = ROOT / "frontend"
MAX_BODY_BYTES = 4 * MAX_FILE_BYTES + 1024 * 1024       # four scans plus the form around them
MAX_STUDY_BYTES = 4 * 1024**3                           # a whole hospital study; usually a few hundred MB
STUDY_PATHS = r"/api/imports|/api/cases/[^/]+/dicom"    # the addresses that take one

# Python asks the Windows registry for file types, where another program may have set .js to text/plain;
# with "nosniff" the browser would then refuse to run the page. So the types we serve are fixed here.
for _type, _suffix in (("text/javascript", ".js"), ("text/javascript", ".mjs"), ("text/css", ".css"),
                       ("application/wasm", ".wasm"), ("font/woff2", ".woff2"), ("image/svg+xml", ".svg")):
    mimetypes.add_type(_type, _suffix)


class Review(BaseModel):
    verdict: Literal["ok", "partial", "wrong"]
    note: str = ""


class CaseMeta(BaseModel):
    """PATCH body. Only the fields sent are changed; send "" or null to clear one."""
    model_config = ConfigDict(extra="forbid")
    patient: str | None = None
    study_date: str | None = None


class Roles(BaseModel):
    """Which series is which sequence; null = not acquired."""
    model_config = ConfigDict(extra="forbid")
    flair: str | None = None
    t1: str | None = None
    t1ce: str | None = None
    t2: str | None = None


class ImportedCase(BaseModel):
    model_config = ConfigDict(extra="forbid")
    study: str
    roles: Roles
    name: str = ""
    patient: str | None = None
    study_date: str | None = None


class ChangeRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    earlier: str
    later: str


# What our own code raises on purpose, with a message for the user.
_EXPECTED = (CaseError, CaseNotFound, CaseBusy, PrepError, InteropError, ImportNotFound, StarletteHTTPException, OSError)


def _unnamed(exc: Exception) -> HTTPException:
    """An unforeseen error while raw files were read. Its text may quote a patient's data, so only its kind is told."""
    logger.warning("Unexpected %s while reading raw files", type(exc).__name__)
    return HTTPException(500, f"Dosyalar işlenirken beklenmeyen bir hata oldu ({type(exc).__name__}).")


def create_app(
    cases_dir: Path = CASES_DIR,
    models_dir: Path = ROOT / "models",
    demo_case_dir: Path = ROOT / "data" / "demo_case",
    background: bool = True,
) -> FastAPI:
    """Build the app. ``background=False`` runs analysis inline (used by tests)."""
    @asynccontextmanager
    async def lifespan(_: FastAPI):
        yield
        imports.close()         # raw hospital files do not outlive the program

    app = FastAPI(title="NeuraScan", docs_url=None, redoc_url=None, openapi_url=None, lifespan=lifespan)
    # The last one added sees a request first: refuse foreign hosts, then foreign origins and huge bodies.
    app.add_middleware(LocalOnlyMiddleware, max_body_bytes=MAX_BODY_BYTES,
                       large_paths=STUDY_PATHS, large_body_bytes=MAX_STUDY_BYTES)
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=ALLOWED_HOSTS, www_redirect=False)
    store = app.state.store = CaseStore(Path(cases_dir), Path(models_dir))
    imports = app.state.imports = ImportStore(store.cases_dir)
    changes = app.state.changes = ChangeMaps(store)
    models_dir, demo_case_dir = Path(models_dir), Path(demo_case_dir)
    git_commit()        # remembered now: an update pulled while the program runs does not change the running code

    # ---- errors: one place that turns them into an HTTP status and a Turkish message ------------
    def answer(status: int, message: str) -> JSONResponse:
        return JSONResponse({"detail": message}, status)

    app.add_exception_handler(CaseError, lambda _, exc: answer(400, str(exc)))
    app.add_exception_handler(CompareError, lambda _, exc: answer(400, str(exc)))
    app.add_exception_handler(InteropError, lambda _, exc: answer(400, str(exc)))
    app.add_exception_handler(PrepError, lambda _, exc: answer(507 if exc.code == "disk_full" else 400, str(exc)))
    app.add_exception_handler(ImportNotFound, lambda *_: answer(
        404, "Yüklenen dosyalar artık yok (süre doldu ya da vazgeçildi). Yeniden yükle."))
    app.add_exception_handler(ChangeNotFound, lambda *_: answer(404, "Değişim haritası bulunamadı. Yeniden başlat."))
    app.add_exception_handler(CaseNotFound, lambda *_: answer(404, "Vaka bulunamadı."))
    app.add_exception_handler(CaseBusy, lambda _, exc: answer(409, str(exc)))

    @app.exception_handler(OSError)
    def disk_error(request: Request, exc: OSError) -> JSONResponse:
        case_id = request.path_params.get("case_id")
        if isinstance(exc, FileNotFoundError) and case_id and store.case_dir(case_id) is None:
            return answer(404, "Vaka bulunamadı.")      # deleted in another window while this was being worked on
        if is_disk_full(exc):
            return answer(507, DISK_FULL)
        if isinstance(exc, PermissionError):        # Windows: a file of the case is open elsewhere
            return answer(409, "Vakanın bir dosyası şu an kullanımda ya da yazma izni yok. Biraz sonra yeniden dene.")
        raise exc

    @app.exception_handler(StarletteHTTPException)
    def http_error(_: Request, exc: StarletteHTTPException) -> JSONResponse:
        # A disk that fills up while the upload is still arriving is reported by FastAPI as a plain 400.
        if is_disk_full(exc.__cause__):
            return answer(507, DISK_FULL)
        return JSONResponse({"detail": exc.detail}, exc.status_code, headers=exc.headers)

    @app.exception_handler(RequestValidationError)
    def invalid_request(_: Request, exc: RequestValidationError) -> JSONResponse:
        # The default answer repeats the input, which cannot be sent back when it is not valid text.
        return JSONResponse({"detail": [{"loc": list(e["loc"]), "msg": e["msg"]} for e in exc.errors()]}, 422)

    # ---- helpers -----------------------------------------------------------------------------------
    def run_job(job: Callable[[str], None], case_id: str) -> None:
        """Run a reserved job (store.analyze, store.compute_stability, changes.run)."""
        if background:
            threading.Thread(target=job, args=(case_id,), daemon=True).start()
        else:
            job(case_id)

    def require_case(case_id: str) -> dict:
        case = store.get(case_id)
        if case is None:
            raise HTTPException(404, "Vaka bulunamadı.")
        return case

    def require_model() -> None:
        model = describe_model(models_dir)
        if not model["available"]:
            raise HTTPException(
                503, model["problem"] or "Model dosyası yok. Eğittiğin best_model.pt dosyasını models/ klasörüne koy "
                     "ya da `python -m backend.make_demo` ile demo model üret."
            )

    def require_done(case_id: str, what: str) -> dict:
        case = require_case(case_id)
        if case["status"] != "done":
            raise HTTPException(409, f"{what} yalnızca analizi tamamlanmış vakalar için üretilir.")
        return case

    def create_and_start(name: str, uploads: dict[str, BinaryIO], patient: str = "", study_date: str = "") -> dict:
        case_id = store.create(name, uploads, patient=patient, study_date=study_date)["id"]
        store.reserve(case_id)   # busy from now on, even before the thread runs
        run_job(store.analyze, case_id)
        return store.get(case_id)

    @app.get("/api/model")
    def model() -> dict:
        info = describe_model(models_dir)
        info["app_version"] = __version__       # the start script asks: is the copy that is already open this one?
        info["demo_case_available"] = all((demo_case_dir / f"{m}.nii.gz").is_file() for m in MODALITIES)
        info["cloud_service"] = cloud_service(store.cases_dir)
        return info

    @app.get("/api/cases")
    def list_cases() -> list[dict]:
        return store.list()

    @app.post("/api/cases", status_code=201)
    def upload_case(    # not async: checking the files is slow, so it runs in a worker thread
        flair: UploadFile = File(...), t1: UploadFile = File(...),
        t1ce: UploadFile = File(...), t2: UploadFile = File(...),
        name: str = Form(""), patient: str = Form(""), study_date: str = Form(""),
    ) -> dict:
        require_model()
        # FastAPI has already put large files in temporary files on disk; .file reads from there.
        uploads = {"flair": flair.file, "t1": t1.file, "t1ce": t1ce.file, "t2": t2.file}
        return create_and_start(name, uploads, patient, study_date)

    @app.post("/api/cases/demo", status_code=201)
    def demo_case() -> dict:
        require_model()
        paths = {m: demo_case_dir / f"{m}.nii.gz" for m in MODALITIES}
        if not all(p.is_file() for p in paths.values()):
            raise HTTPException(404, "Örnek vaka yok. `python -m backend.make_demo` çalıştır.")
        with ExitStack() as files:
            uploads = {m: files.enter_context(open(p, "rb")) for m, p in paths.items()}
            return create_and_start("Örnek vaka (sahte veri)", uploads)

    # ---- raw hospital files -----------------------------------------------------------------------------
    @app.post("/api/imports", status_code=201)
    async def import_files(request: Request) -> dict:
        """Receive a ZIP or loose DICOM/NIfTI files and say which series are in them."""
        folder = await run_in_threadpool(imports.new_folder)
        try:
            names, _ = await receive_files(request, folder)
            return await run_in_threadpool(imports.open, folder, names)
        except BaseException as exc:        # also when the browser goes away in the middle
            imports.discard(folder)
            if isinstance(exc, Exception) and not isinstance(exc, _EXPECTED):
                raise _unnamed(exc) from None
            raise

    @app.get("/api/imports/{import_id}/preview/{filename}")
    def import_preview(import_id: str, filename: str) -> Response:
        source = imports.get(import_id).find(filename.removesuffix(".png"))
        try:
            return Response(preview_png(source), media_type="image/png")
        except PrepError as exc:
            raise HTTPException(404, str(exc)) from None
        except Exception as exc:  # noqa: BLE001
            raise _unnamed(exc) from None

    @app.delete("/api/imports/{import_id}", status_code=204)
    def cancel_import(import_id: str) -> Response:
        imports.cancel(import_id)
        return Response(status_code=204)

    @app.post("/api/imports/{import_id}/case", status_code=201)
    def case_from_import(import_id: str, body: ImportedCase) -> dict:
        require_model()
        roles = body.roles.model_dump()
        missing = [m for m in MODALITIES if not roles[m]]
        if missing and not describe_model(models_dir)["supports_missing"]:
            raise CaseError("Bu model dört sekansın dördünü de ister; eksik: "
                            + ", ".join(MODALITY_LABELS[m] for m in missing) + ".")
        item = imports.take(import_id)
        try:
            chosen = item.choose(body.study, roles)
            inputs = {role: s.path if isinstance(s, RawVolume) else s for role, s in chosen.items()}
            raw = RawScans(inputs, item.folder, lambda: imports.discard(item.folder))
            case_id = store.create_from_raw(body.name, raw, body.patient, body.study_date)["id"]
        except Exception:
            imports.give_back(item)         # the user can correct the form and send it again
            raise
        run_job(store.analyze, case_id)
        return store.get(case_id)

    @app.post("/api/cases/{case_id}/dicom")
    async def dicom_file(case_id: str, request: Request) -> Response:
        """The drawing as DICOM on the original study, which the user sends along. Carries the patient's identity."""
        require_done(case_id, "DICOM dosyası")
        folder = await run_in_threadpool(imports.new_folder)

        def make(names: dict[Path, str], kind: str) -> tuple[bytes, str, str]:
            dicom, _ = sort_files(folder, names)
            work = folder / "calisma"
            work.mkdir()
            return export_dicom(store, case_id, dicom, work, kind)

        try:
            names, fields = await receive_files(request, folder)
            kind = fields.get("format", "seg")
            if kind not in FORMATS:
                raise CaseError("Biçim \"seg\" ya da \"sr\" olmalı.")
            content, name, media_type = await run_in_threadpool(make, names, kind)
        except Exception as exc:
            if not isinstance(exc, _EXPECTED):
                raise _unnamed(exc) from None
            raise
        finally:
            imports.discard(folder)
        return Response(content, media_type=media_type, headers={"Content-Disposition": f'attachment; filename="{name}"'})

    @app.post("/api/cases/sample", status_code=201)
    def sample_case() -> dict:
        """Open the bundled sample patient (two studies, already analysed). Needs no model file."""
        return open_sample(store)

    @app.get("/api/cases/{case_id}")
    def get_case(case_id: str) -> dict:
        return require_case(case_id)

    @app.patch("/api/cases/{case_id}")
    def update_meta(case_id: str, body: CaseMeta) -> dict:
        return store.set_meta(case_id, body.model_dump(exclude_unset=True))

    @app.delete("/api/cases/{case_id}", status_code=204)
    def delete_case(case_id: str) -> Response:
        store.delete(case_id)
        return Response(status_code=204)

    # ---- jobs ------------------------------------------------------------------------------------------
    @app.post("/api/cases/{case_id}/analyze", status_code=202)
    def retry_analysis(case_id: str) -> dict:
        """Try a failed analysis again with the scans already stored."""
        if require_case(case_id).get("broken"):
            raise HTTPException(409, "Vaka kaydı bozuk; yeniden analiz edilemez. Dosyaları yeni vaka olarak yükle.")
        require_model()
        store.requeue(case_id)
        run_job(store.analyze, case_id)
        return store.get(case_id)

    @app.post("/api/cases/{case_id}/stability", status_code=202)
    def stability(case_id: str) -> dict:
        require_case(case_id)
        require_model()
        if store.start_stability(case_id):
            run_job(store.compute_stability, case_id)
        return store.get(case_id)

    # ---- the radiologist's correction ---------------------------------------------------------------------
    @app.put("/api/cases/{case_id}/correction")
    async def save_correction(case_id: str, request: Request) -> dict:
        """The body is the corrected mask itself (NIfTI bytes, as NiiVue saves a drawing)."""
        require_case(case_id)
        with tempfile.TemporaryDirectory(prefix="neurascan-", ignore_cleanup_errors=True) as tmp:
            drawing = Path(tmp) / "correction"
            size = 0
            with open(drawing, "wb") as out:
                async for chunk in request.stream():
                    size += len(chunk)
                    if size > MAX_FILE_BYTES:
                        raise HTTPException(413, "Düzeltme maskesi çok büyük.")
                    out.write(chunk)
            return await run_in_threadpool(store.save_correction, case_id, drawing)

    @app.delete("/api/cases/{case_id}/correction")
    def undo_correction(case_id: str) -> dict:
        return store.delete_correction(case_id)

    # ---- comparing and exporting -------------------------------------------------------------------------------
    @app.get("/api/compare")
    def compare_endpoint(a: str, b: str) -> dict:
        """a = earlier study (baseline), b = later study."""
        return compare_cases(require_case(a), require_case(b))

    @app.post("/api/change", status_code=202)
    def start_change(body: ChangeRequest) -> dict:
        """Where did the tumour change between two cases? Returns at once; ask GET /api/change/{key} for the result."""
        record, start = changes.request(body.earlier, body.later)
        if not start:
            return record
        run_job(changes.run, record["key"])
        # The answer to "start this" is that it started. Asking again here would race with the job: it may already
        # have failed, or be finished and deleted together with its case, and then this would be a 404.
        return record if background else changes.get(record["key"])

    @app.get("/api/change/{key}")
    def get_change(key: str) -> dict:
        return changes.get(key)

    @app.get("/api/change/{key}/volumes/{filename}")
    def change_volume(key: str, filename: str) -> FileResponse:
        return FileResponse(changes.file(key, filename), media_type="application/gzip",
                            headers={"Cache-Control": "no-store"})

    @app.get("/api/timeline")
    def patient_timeline(patient: str) -> dict:
        return timeline(store.all(), patient)

    @app.get("/api/cases/{case_id}/export.json")
    def export(case_id: str) -> JSONResponse:
        content = export_case(require_done(case_id, "Dışa aktarma dosyası"))
        return JSONResponse(content, headers={
            "Content-Disposition": f'attachment; filename="neurascan-{case_id}.json"'})

    @app.get("/api/cases/{case_id}/export.fhir.json")
    def export_fhir(case_id: str) -> JSONResponse:
        content = fhir.bundle(require_done(case_id, "FHIR dosyası"))
        return JSONResponse(content, media_type="application/fhir+json", headers={
            "Content-Disposition": f'attachment; filename="neurascan-{case_id}.fhir.json"'})

    @app.get("/api/cases/{case_id}/volumes/{filename}")
    def volume(case_id: str, filename: str) -> FileResponse:
        case = require_case(case_id)
        name = filename.removesuffix(".nii.gz")
        # One address for the current correction; on disk every revision has its own file.
        path = store.case_dir(case_id) / (corrected_mask_file(case) if name == "seg_corrected" else f"{name}.nii.gz")
        if name not in VOLUME_NAMES or not filename.endswith(".nii.gz") or not path.is_file():
            raise HTTPException(404, "Dosya bulunamadı.")
        if name in ("seg_corrected", "stability"):     # only together with the numbers that belong to it
            field = case["correction" if name == "seg_corrected" else "stability"] or {}
            if name == "stability" and field.get("status") != "done" or not field:
                raise HTTPException(404, "Dosya bulunamadı.")
        return FileResponse(path, media_type="application/gzip", headers={"Cache-Control": "no-store"})

    @app.put("/api/cases/{case_id}/review")
    def review(case_id: str, body: Review) -> dict:
        return store.set_review(case_id, body.verdict, body.note)

    @app.get("/api/cases/{case_id}/report.pdf")
    def report(case_id: str, compare: str | None = None) -> Response:
        """``?compare=<id>`` adds a comparison with that case (order: see compare.order_pair)."""
        for _ in range(3):
            case, other = require_done(case_id, "Rapor"), require_case(compare) if compare else None
            comparison = change = None
            if other:
                pair = order_pair(case, other)
                comparison, change = compare_cases(*pair), changes.for_report(*pair)
            pdf = problem = None
            try:
                pdf = build_report(case, store.case_dir(case_id) or Path(), comparison=comparison, change=change,
                                   other=other)
            except OSError as exc:          # perhaps a file that a correction or deletion has just removed
                problem = exc
            # Drawing takes seconds. Numbers and pictures must belong to the same drawings, so look again.
            drawn = [drawing_version(c) for c in (case, other) if c]
            if drawn == [drawing_version(require_case(c["id"])) for c in (case, other) if c]:
                if problem:
                    raise problem
                return Response(pdf, media_type="application/pdf",
                                headers={"Content-Disposition": f'inline; filename="neurascan-{case_id}.pdf"'})
        raise CaseBusy("Rapor hazırlanırken çizim değişti. Yeniden dene.")

    # The frontend is plain files; mounted last so /api/* wins.
    app.mount("/", StaticFiles(directory=FRONTEND, html=True), name="frontend")
    return app
