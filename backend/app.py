"""HTTP API + static frontend.

    python -m backend            # then open http://127.0.0.1:8000

Everything runs on this machine; the server makes no outbound requests.
"""

from __future__ import annotations

import mimetypes
import tempfile
import threading
from contextlib import ExitStack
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

from backend.cases import DISK_FULL, VOLUME_NAMES, CaseBusy, CaseError, CaseNotFound, CaseStore, is_disk_full
from backend.compare import CompareError, compare_cases, order_pair
from backend.effective import corrected_mask_file
from backend.exports import export_case, timeline
from backend.folder_lock import CASES_DIR
from backend.model_info import describe_model
from backend.provenance import git_commit
from backend.report import build_report
from backend.sample import open_sample
from backend.scans import MAX_FILE_BYTES
from backend.security import ALLOWED_HOSTS, LocalOnlyMiddleware
from src.brats.data import MODALITIES

ROOT = Path(__file__).resolve().parent.parent
FRONTEND = ROOT / "frontend"
MAX_BODY_BYTES = 4 * MAX_FILE_BYTES + 1024 * 1024       # four scans plus the form around them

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


def create_app(
    cases_dir: Path = CASES_DIR,
    models_dir: Path = ROOT / "models",
    demo_case_dir: Path = ROOT / "data" / "demo_case",
    background: bool = True,
) -> FastAPI:
    """Build the app. ``background=False`` runs analysis inline (used by tests)."""
    app = FastAPI(title="NeuraScan", docs_url=None, redoc_url=None, openapi_url=None)
    # The last one added sees a request first: refuse foreign hosts, then foreign origins and huge bodies.
    app.add_middleware(LocalOnlyMiddleware, max_body_bytes=MAX_BODY_BYTES)
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=ALLOWED_HOSTS, www_redirect=False)
    store = app.state.store = CaseStore(Path(cases_dir), Path(models_dir))
    models_dir, demo_case_dir = Path(models_dir), Path(demo_case_dir)
    git_commit()        # remembered now: an update pulled while the program runs does not change the running code

    # ---- errors: one place that turns them into an HTTP status and a Turkish message ------------
    def answer(status: int, message: str) -> JSONResponse:
        return JSONResponse({"detail": message}, status)

    app.add_exception_handler(CaseError, lambda _, exc: answer(400, str(exc)))
    app.add_exception_handler(CompareError, lambda _, exc: answer(400, str(exc)))
    app.add_exception_handler(CaseNotFound, lambda *_: answer(404, "Vaka bulunamadı."))
    app.add_exception_handler(CaseBusy, lambda _, exc: answer(409, str(exc)))

    @app.exception_handler(OSError)
    def disk_error(_: Request, exc: OSError) -> JSONResponse:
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
    def run_job(job, case_id: str) -> None:
        """Run a reserved job (store.analyze or store.compute_stability)."""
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
        if not describe_model(models_dir)["available"]:
            raise HTTPException(
                503, "Model dosyası yok. Eğittiğin best_model.pt dosyasını models/ klasörüne koy "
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
        info["demo_case_available"] = all((demo_case_dir / f"{m}.nii.gz").is_file() for m in MODALITIES)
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

    @app.get("/api/timeline")
    def patient_timeline(patient: str) -> dict:
        return timeline(store.all(), patient)

    @app.get("/api/cases/{case_id}/export.json")
    def export(case_id: str) -> JSONResponse:
        content = export_case(require_done(case_id, "Dışa aktarma dosyası"))
        return JSONResponse(content, headers={
            "Content-Disposition": f'attachment; filename="neurascan-{case_id}.json"'})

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
        case = require_done(case_id, "Rapor")
        comparison = compare_cases(*order_pair(case, require_case(compare))) if compare else None
        pdf = build_report(case, store.case_dir(case_id), comparison=comparison)
        return Response(pdf, media_type="application/pdf",
                        headers={"Content-Disposition": f'inline; filename="neurascan-{case_id}.pdf"'})

    # The frontend is plain files; mounted last so /api/* wins.
    app.mount("/", StaticFiles(directory=FRONTEND, html=True), name="frontend")
    return app
