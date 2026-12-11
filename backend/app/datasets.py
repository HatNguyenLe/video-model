import csv
import json
import os
import shutil
import subprocess
import sys
import threading
import time
import zipfile
from pathlib import Path

from fastapi import HTTPException, UploadFile

from .config import Settings
from .utils import check_name, check_repo_id, dir_size, read_json, tail_file, write_json

VIDEO_EXT = {".mp4", ".mov", ".webm", ".mkv", ".avi"}
IMAGE_EXT = {".jpg", ".jpeg", ".png", ".webp"}
CAPTION_FILES = ("prompt.txt", "prompts.txt", "caption.txt", "captions.txt")
VIDEO_LIST_FILES = ("videos.txt", "video.txt")
METADATA_FILES = ("metadata.csv", "metadata.json", "metadata.jsonl")
META_FILE = ".vm_meta.json"
BACKEND_DIR = Path(__file__).resolve().parent.parent


def _count_metadata_rows(path: Path) -> int:
    if path.suffix == ".csv":
        with open(path, newline="", encoding="utf-8") as f:
            return sum(1 for _ in csv.DictReader(f))
    if path.suffix == ".jsonl":
        return sum(1 for line in path.read_text(encoding="utf-8").splitlines() if line.strip())
    data = json.loads(path.read_text(encoding="utf-8"))
    return len(data) if isinstance(data, list) else 0


def _non_empty_lines(path: Path) -> int:
    return sum(1 for line in path.read_text(encoding="utf-8").splitlines() if line.strip())


def validate_dataset(path: Path) -> dict:
    """Detect the finetrainers dataset format and report problems."""
    res = {"format": None, "num_samples": 0, "num_videos": 0, "num_images": 0, "warnings": [], "ok": False}
    files = [p for p in path.iterdir() if p.is_file()] if path.exists() else []
    names = {p.name.lower(): p for p in files}

    meta = next((names[n] for n in METADATA_FILES if n in names), None)
    captions = next((names[n] for n in CAPTION_FILES if n in names), None)
    vlist = next((names[n] for n in VIDEO_LIST_FILES if n in names), None)

    all_media = [p for p in path.rglob("*") if p.is_file() and p.suffix.lower() in VIDEO_EXT | IMAGE_EXT]
    res["num_videos"] = sum(1 for p in all_media if p.suffix.lower() in VIDEO_EXT)
    res["num_images"] = len(all_media) - res["num_videos"]

    try:
        if meta:
            res["format"] = "metadata"
            res["num_samples"] = _count_metadata_rows(meta)
        elif captions and vlist:
            res["format"] = "two_file"
            n_cap, n_vid = _non_empty_lines(captions), _non_empty_lines(vlist)
            res["num_samples"] = min(n_cap, n_vid)
            if n_cap != n_vid:
                res["warnings"].append(f"{captions.name} có {n_cap} dòng nhưng {vlist.name} có {n_vid} dòng.")
            missing = [
                line.strip()
                for line in vlist.read_text(encoding="utf-8").splitlines()
                if line.strip() and not (path / line.strip()).exists()
            ]
            if missing:
                res["warnings"].append(f"{len(missing)} file trong {vlist.name} không tồn tại, ví dụ: {missing[:5]}")
        else:
            res["format"] = "caption_pair"
            media = [p for p in files if p.suffix.lower() in VIDEO_EXT | IMAGE_EXT]
            missing = [p.name for p in media if not p.with_suffix(".txt").exists()]
            res["num_samples"] = len(media) - len(missing)
            if missing:
                res["warnings"].append(f"{len(missing)} video/ảnh thiếu file caption .txt cùng tên, ví dụ: {missing[:5]}")
            nested = len(all_media) - len(media)
            if nested:
                res["warnings"].append(f"{nested} file media nằm trong thư mục con sẽ bị bỏ qua ở định dạng caption-pair.")
    except (OSError, ValueError, UnicodeDecodeError) as e:
        res["warnings"].append(f"Không đọc được dataset: {e}")

    res["ok"] = res["num_samples"] > 0
    if not res["ok"]:
        res["warnings"].append(
            "Không tìm thấy mẫu hợp lệ. Hỗ trợ: (1) a.mp4 + a.txt, (2) prompt.txt + videos.txt, (3) metadata.csv/json/jsonl."
        )
    return res


def _safe_extract(zf: zipfile.ZipFile, dest: Path) -> None:
    dest = dest.resolve()
    for member in zf.infolist():
        if member.filename.startswith("__MACOSX") or member.is_dir():
            continue
        target = (dest / member.filename).resolve()
        if not target.is_relative_to(dest):
            raise HTTPException(400, f"File zip chứa đường dẫn không an toàn: {member.filename}")
        target.parent.mkdir(parents=True, exist_ok=True)
        with zf.open(member) as src, open(target, "wb") as out:
            shutil.copyfileobj(src, out, 1024 * 1024)


def _flatten_single_dir(dest: Path) -> None:
    entries = [p for p in dest.iterdir() if p.name != META_FILE]
    if len(entries) == 1 and entries[0].is_dir():
        inner = entries[0]
        for child in inner.iterdir():
            shutil.move(str(child), str(dest / child.name))
        inner.rmdir()


class DatasetManager:
    def __init__(self, settings: Settings):
        self.s = settings
        self._procs: dict[str, subprocess.Popen] = {}
        self._lock = threading.Lock()

    def path(self, name: str) -> Path:
        return self.s.datasets_dir / check_name(name, "Tên dataset")

    def info(self, name: str) -> dict:
        p = self.path(name)
        if not p.is_dir():
            raise HTTPException(404, f"Không có dataset {name}")
        meta = read_json(p / META_FILE, {})
        out = {"name": name, "path": str(p), "size_bytes": dir_size(p), **meta}
        if meta.get("status") == "downloading":
            return out
        if meta.get("status") == "failed":
            out["log_tail"] = tail_file(p / ".vm_download.log", 4000)
        out.update(validate_dataset(p))
        return out

    def list(self) -> list[dict]:
        return [self.info(p.name) for p in sorted(self.s.datasets_dir.iterdir()) if p.is_dir() and not p.name.startswith(".")]

    async def upload_zip(self, name: str, file: UploadFile) -> dict:
        dest = self.path(name)
        if dest.exists():
            raise HTTPException(409, f"Dataset {name} đã tồn tại.")
        tmp_dir = self.s.datasets_dir / ".uploads"
        tmp_dir.mkdir(exist_ok=True)
        tmp = tmp_dir / f"{name}-{int(time.time())}.zip"
        try:
            with open(tmp, "wb") as out:
                while chunk := await file.read(8 * 1024 * 1024):
                    out.write(chunk)
            dest.mkdir(parents=True)
            try:
                with zipfile.ZipFile(tmp) as zf:
                    _safe_extract(zf, dest)
            except zipfile.BadZipFile:
                raise HTTPException(400, "File tải lên không phải zip hợp lệ.")
            _flatten_single_dir(dest)
            write_json(dest / META_FILE, {"source": "upload", "status": "ready", "created_at": time.time()})
        except HTTPException:
            shutil.rmtree(dest, ignore_errors=True)
            raise
        finally:
            tmp.unlink(missing_ok=True)
        return self.info(name)

    def clone_from_hub(self, name: str, repo_id: str) -> dict:
        check_repo_id(repo_id)
        dest = self.path(name)
        if dest.exists():
            raise HTTPException(409, f"Dataset {name} đã tồn tại.")
        dest.mkdir(parents=True)
        write_json(dest / META_FILE, {"source": f"hf:{repo_id}", "status": "downloading", "created_at": time.time()})
        cmd = [sys.executable, "-m", "app.hf_download", repo_id, str(dest), "--repo-type", "dataset"]
        env = None
        if self.s.hf_token:
            env = {**os.environ, "HF_TOKEN": self.s.hf_token}
        with open(dest / ".vm_download.log", "ab") as log:
            proc = subprocess.Popen(cmd, cwd=BACKEND_DIR, stdout=log, stderr=subprocess.STDOUT, env=env)
        with self._lock:
            self._procs[name] = proc

        def watch():
            rc = proc.wait()
            with self._lock:
                self._procs.pop(name, None)
            if dest.exists():
                meta = read_json(dest / META_FILE, {})
                meta.update(status="ready" if rc == 0 else "failed", returncode=rc)
                write_json(dest / META_FILE, meta)

        threading.Thread(target=watch, daemon=True).start()
        return self.info(name)

    def delete(self, name: str) -> None:
        p = self.path(name)
        if not p.is_dir():
            raise HTTPException(404, f"Không có dataset {name}")
        with self._lock:
            proc = self._procs.pop(name, None)
        if proc:
            proc.kill()
            proc.wait(timeout=15)
        shutil.rmtree(p)
