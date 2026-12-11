import logging
import secrets
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, Query, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse, PlainTextResponse
from fastapi.staticfiles import StaticFiles
from huggingface_hub import HfApi
from pydantic import BaseModel

from .catalog import Catalog
from .config import Settings
from .datasets import DatasetManager
from .downloads import DownloadManager
from .system import system_info
from .training import RunManager, TrainParams
from .utils import check_repo_id

log = logging.getLogger("video-model")
FRONTEND_DIR = Path(__file__).resolve().parent.parent.parent / "frontend"


class DownloadRequest(BaseModel):
    repo_id: str
    revision: str | None = None
    allow_patterns: list[str] | None = None


class RepoRequest(BaseModel):
    repo_id: str


class DatasetCloneRequest(BaseModel):
    name: str
    repo_id: str


class CreateRunRequest(BaseModel):
    params: TrainParams
    script: str | None = None
    start: bool = True


def create_app(settings: Settings | None = None) -> FastAPI:
    s = settings or Settings()
    s.ensure_dirs()
    if not s.admin_token:
        log.warning("ADMIN_TOKEN chưa được đặt - API không có xác thực. KHÔNG mở cổng ra Internet!")

    catalog = Catalog()
    downloads = DownloadManager(s)
    datasets = DatasetManager(s)
    runs = RunManager(s, catalog, downloads, datasets)

    app = FastAPI(title="Video Model Manager", version="1.0.0")
    app.state.settings = s

    @app.middleware("http")
    async def auth(request: Request, call_next):
        path = request.url.path
        if s.admin_token and path.startswith("/api/") and path != "/api/health":
            header = request.headers.get("authorization", "")
            token = header[7:] if header.lower().startswith("bearer ") else ""
            if not secrets.compare_digest(token.encode(), s.admin_token.encode()):
                return JSONResponse({"detail": "Unauthorized"}, status_code=401)
        response = await call_next(request)
        if not path.startswith("/api/"):
            response.headers["Cache-Control"] = "no-cache"
        return response

    # ---------- system ----------
    @app.get("/api/health")
    def health():
        return {"ok": True, "auth_required": bool(s.admin_token)}

    @app.get("/api/system")
    def system():
        return system_info(s)

    # ---------- catalog & hub ----------
    @app.get("/api/catalog")
    def get_catalog():
        return [{**m, "local": downloads.status(m["repo_id"])} for m in catalog.models]

    @app.get("/api/hub/search")
    def hub_search(
        q: str = "",
        task: str = Query("text-to-video", pattern="^(text-to-video|image-to-video|video-to-video|any)$"),
        limit: int = Query(30, ge=1, le=100),
    ):
        api = HfApi(token=s.hf_token)
        try:
            results = api.list_models(
                search=q or None,
                pipeline_tag=None if task == "any" else task,
                sort="downloads",
                limit=limit,
            )
            items = [
                {
                    "repo_id": m.id,
                    "downloads": m.downloads,
                    "likes": m.likes,
                    "pipeline_tag": m.pipeline_tag,
                    "library": getattr(m, "library_name", None),
                    "tags": [t for t in (m.tags or []) if t.startswith(("license:", "diffusers", "lora"))][:6],
                    "created_at": m.created_at.isoformat() if m.created_at else None,
                }
                for m in results
            ]
        except Exception as e:  # network / hub errors
            raise HTTPException(502, f"Không tìm được trên Hugging Face: {e}")
        for it in items:
            it["in_catalog"] = catalog.by_repo(it["repo_id"]) is not None
            it["local_status"] = downloads.status(it["repo_id"])["status"]
        return items

    @app.post("/api/hub/estimate")
    def hub_estimate(req: DownloadRequest):
        return downloads.estimate(req.repo_id, req.revision, req.allow_patterns)

    # ---------- local models ----------
    @app.get("/api/models")
    def list_models():
        return downloads.list_local()

    @app.get("/api/models/status")
    def model_status(repo_id: str):
        return downloads.status(check_repo_id(repo_id))

    @app.post("/api/models/download")
    def download(req: DownloadRequest):
        allow = req.allow_patterns
        if allow is None:
            entry = catalog.by_repo(req.repo_id)
            allow = entry.get("allow_patterns") if entry else None
        return downloads.start(req.repo_id, req.revision, allow or None)

    @app.post("/api/models/cancel")
    def cancel(req: RepoRequest):
        return downloads.cancel(req.repo_id)

    @app.delete("/api/models")
    def delete_model(repo_id: str):
        downloads.delete(repo_id)
        return {"deleted": repo_id}

    # ---------- datasets ----------
    @app.get("/api/datasets")
    def list_datasets():
        return datasets.list()

    @app.get("/api/datasets/{name}")
    def dataset_info(name: str):
        return datasets.info(name)

    @app.post("/api/datasets/upload")
    async def upload_dataset(name: str = Form(...), file: UploadFile = File(...)):
        return await datasets.upload_zip(name, file)

    @app.post("/api/datasets/clone")
    def clone_dataset(req: DatasetCloneRequest):
        return datasets.clone_from_hub(req.name, req.repo_id)

    @app.delete("/api/datasets/{name}")
    def delete_dataset(name: str):
        datasets.delete(name)
        return {"deleted": name}

    # ---------- fine-tune runs ----------
    @app.post("/api/runs/preview")
    def preview_run(params: TrainParams):
        return runs.build(params)

    @app.post("/api/runs")
    def create_run(req: CreateRunRequest):
        return runs.create(req.params, req.script, req.start)

    @app.get("/api/runs")
    def list_runs():
        return runs.list()

    @app.get("/api/runs/{name}")
    def run_info(name: str):
        return runs.info(name)

    @app.get("/api/runs/{name}/logs", response_class=PlainTextResponse)
    def run_logs(name: str, max_bytes: int = Query(64_000, ge=1000, le=2_000_000)):
        return runs.logs(name, max_bytes)

    @app.get("/api/runs/{name}/script", response_class=PlainTextResponse)
    def run_script(name: str):
        return runs.script(name)

    @app.post("/api/runs/{name}/start")
    def start_run(name: str):
        return runs.start(name)

    @app.post("/api/runs/{name}/stop")
    def stop_run(name: str):
        return runs.stop(name)

    @app.delete("/api/runs/{name}")
    def delete_run(name: str):
        runs.delete(name)
        return {"deleted": name}

    # ---------- frontend ----------
    if FRONTEND_DIR.is_dir():
        app.mount("/static", StaticFiles(directory=FRONTEND_DIR), name="static")

        @app.get("/", include_in_schema=False)
        def index():
            return FileResponse(FRONTEND_DIR / "index.html")

    return app
