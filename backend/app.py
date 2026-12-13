"""HTTP API + static frontend.

    python -m backend            # then open http://127.0.0.1:8000

Everything runs on this machine; the server makes no outbound requests.
"""

from __future__ import annotations

import threading
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict

from backend.cases import VOLUME_NAMES, CaseBusy, CaseError, CaseStore
from backend.compare import CompareError, compare_cases, order_pair
from backend.model_info import describe_model
from backend.report import build_report

ROOT = Path(__file__).resolve().parent.parent
FRONTEND = ROOT / "frontend"
MAX_UPLOAD_BYTES = 400 * 1024 * 1024  # per file; a BraTS volume is a few MB


class Review(BaseModel):
    verdict: Literal["ok", "partial", "wrong"]
    note: str = ""


class CaseMeta(BaseModel):
    """PATCH body. Only the fields sent are changed; send "" or null to clear one."""
    model_config = ConfigDict(extra="forbid")
    patient: str | None = None
    study_date: str | None = None


def create_app(
    cases_dir: Path = ROOT / "data" / "cases",
    models_dir: Path = ROOT / "models",
    demo_case_dir: Path = ROOT / "data" / "demo_case",
    background: bool = True,
) -> FastAPI:
    """Build the app. ``background=False`` runs analysis inline (used by tests)."""
    app = FastAPI(title="NeuraScan", docs_url=None, redoc_url=None)
    store = CaseStore(Path(cases_dir), Path(models_dir))
    models_dir, demo_case_dir = Path(models_dir), Path(demo_case_dir)

    def start_analysis(case_id: str) -> None:
        store.reserve(case_id)   # busy from now on, even before the thread runs
        if background:
            threading.Thread(target=store.analyze, args=(case_id,), daemon=True).start()
        else:
            store.analyze(case_id)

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

    def compare_or_400(earlier: dict, later: dict) -> dict:
        try:
            return compare_cases(earlier, later)
        except CompareError as exc:
            raise HTTPException(400, str(exc)) from exc

    def create_and_start(name: str, uploads: dict[str, bytes], patient: str = "", study_date: str = "") -> dict:
        try:
            case = store.create(name, uploads, patient=patient, study_date=study_date)
        except CaseError as exc:
            raise HTTPException(400, str(exc)) from exc
        start_analysis(case["id"])
        return store.get(case["id"])

    @app.get("/api/model")
    def model() -> dict:
        info = describe_model(models_dir)
        info["demo_case_available"] = all((demo_case_dir / f"{m}.nii.gz").is_file() for m in VOLUME_NAMES[:4])
        return info

    @app.get("/api/cases")
    def list_cases() -> list[dict]:
        return store.list()

    @app.post("/api/cases", status_code=201)
    async def upload_case(
        flair: UploadFile = File(...), t1: UploadFile = File(...),
        t1ce: UploadFile = File(...), t2: UploadFile = File(...),
        name: str = Form(""), patient: str = Form(""), study_date: str = Form(""),
    ) -> dict:
        require_model()
        uploads = {}
        for modality, upload in (("flair", flair), ("t1", t1), ("t1ce", t1ce), ("t2", t2)):
            data = await upload.read()
            if len(data) > MAX_UPLOAD_BYTES:
                raise HTTPException(400, f"{modality.upper()} dosyası çok büyük.")
            uploads[modality] = data
        return create_and_start(name, uploads, patient, study_date)

    @app.post("/api/cases/demo", status_code=201)
    def demo_case() -> dict:
        require_model()
        paths = {m: demo_case_dir / f"{m}.nii.gz" for m in VOLUME_NAMES[:4]}
        if not all(p.is_file() for p in paths.values()):
            raise HTTPException(404, "Örnek vaka yok. `python -m backend.make_demo` çalıştır.")
        return create_and_start("Örnek vaka (sahte veri)", {m: p.read_bytes() for m, p in paths.items()})

    @app.get("/api/cases/{case_id}")
    def get_case(case_id: str) -> dict:
        return require_case(case_id)

    @app.patch("/api/cases/{case_id}")
    def update_meta(case_id: str, body: CaseMeta) -> dict:
        require_case(case_id)
        try:
            return store.set_meta(case_id, body.model_dump(exclude_unset=True))
        except CaseError as exc:
            raise HTTPException(400, str(exc)) from exc

    @app.delete("/api/cases/{case_id}", status_code=204)
    def delete_case(case_id: str) -> Response:
        require_case(case_id)
        try:
            store.delete(case_id)
        except CaseBusy as exc:
            raise HTTPException(409, "Analiz sürerken vaka silinemez. Bitmesini bekle.") from exc
        except FileNotFoundError as exc:
            raise HTTPException(404, "Vaka bulunamadı.") from exc
        return Response(status_code=204)

    @app.get("/api/compare")
    def compare_endpoint(a: str, b: str) -> dict:
        """a = earlier study (baseline), b = later study."""
        return compare_or_400(require_case(a), require_case(b))

    @app.get("/api/cases/{case_id}/volumes/{filename}")
    def volume(case_id: str, filename: str) -> FileResponse:
        require_case(case_id)
        name = filename.removesuffix(".nii.gz")
        path = store.case_dir(case_id) / f"{name}.nii.gz"
        if name not in VOLUME_NAMES or not filename.endswith(".nii.gz") or not path.is_file():
            raise HTTPException(404, "Dosya bulunamadı.")
        return FileResponse(path, media_type="application/gzip", headers={"Cache-Control": "no-store"})

    @app.put("/api/cases/{case_id}/review")
    def review(case_id: str, body: Review) -> dict:
        require_case(case_id)
        return store.set_review(case_id, body.verdict, body.note)

    @app.get("/api/cases/{case_id}/report.pdf")
    def report(case_id: str, compare: str | None = None) -> Response:
        """``?compare=<id>`` adds a comparison with that case (order: see compare.order_pair)."""
        case = require_case(case_id)
        if case["status"] != "done":
            raise HTTPException(409, "Rapor yalnızca analizi tamamlanmış vakalar için üretilir.")
        comparison = compare_or_400(*order_pair(case, require_case(compare))) if compare else None
        pdf = build_report(case, store.case_dir(case_id), comparison=comparison)
        return Response(pdf, media_type="application/pdf",
                        headers={"Content-Disposition": f'inline; filename="neurascan-{case_id}.pdf"'})

    # The frontend is plain files; mounted last so /api/* wins.
    app.mount("/", StaticFiles(directory=FRONTEND, html=True), name="frontend")
    return app
