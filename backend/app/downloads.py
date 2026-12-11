import fnmatch
import json
import os
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

from fastapi import HTTPException
from huggingface_hub import HfApi
from huggingface_hub.utils import GatedRepoError, HfHubHTTPError, RepositoryNotFoundError

from .config import Settings
from .utils import check_repo_id, dir_size, pid_alive, read_json, repo_dir_name, tail_file, write_json

META_FILE = ".vm_meta.json"
LOG_FILE = ".vm_download.log"
BACKEND_DIR = Path(__file__).resolve().parent.parent


def _matches(path: str, patterns: list[str] | None) -> bool:
    return not patterns or any(fnmatch.fnmatch(path, p) for p in patterns)


class DownloadManager:
    def __init__(self, settings: Settings):
        self.s = settings
        self._procs: dict[str, subprocess.Popen] = {}
        self._lock = threading.Lock()
        self._recover()

    def model_dir(self, repo_id: str) -> Path:
        return self.s.models_dir / repo_dir_name(check_repo_id(repo_id))

    def _meta_path(self, repo_id: str) -> Path:
        return self.model_dir(repo_id) / META_FILE

    def get_meta(self, repo_id: str) -> dict | None:
        return read_json(self._meta_path(repo_id))

    def _update_meta(self, repo_id: str, /, **changes) -> dict:
        meta = self.get_meta(repo_id) or {}
        meta.update(changes)
        write_json(self._meta_path(repo_id), meta)
        return meta

    def _recover(self) -> None:
        """Mark downloads that were interrupted by a server restart."""
        for meta_path in self.s.models_dir.glob(f"*/{META_FILE}"):
            meta = read_json(meta_path, {})
            if meta.get("status") == "downloading" and not pid_alive(meta.get("pid")):
                meta["status"] = "interrupted"
                write_json(meta_path, meta)

    def estimate(self, repo_id: str, revision: str | None = None, allow_patterns: list[str] | None = None) -> dict:
        check_repo_id(repo_id)
        api = HfApi(token=self.s.hf_token)
        try:
            info = api.model_info(repo_id, revision=revision, files_metadata=True)
        except GatedRepoError:
            raise HTTPException(403, "Model bị giới hạn (gated): hãy chấp nhận điều khoản trên Hugging Face và đặt HF_TOKEN.")
        except RepositoryNotFoundError:
            raise HTTPException(404, f"Không tìm thấy repo {repo_id} (hoặc cần HF_TOKEN).")
        except HfHubHTTPError as e:
            raise HTTPException(502, f"Lỗi Hugging Face: {e}")
        files = [s for s in (info.siblings or []) if _matches(s.rfilename, allow_patterns)]
        return {
            "repo_id": info.id,
            "sha": info.sha,
            "gated": bool(getattr(info, "gated", False)),
            "total_bytes": sum(f.size or 0 for f in files),
            "num_files": len(files),
            "files": [{"path": f.rfilename, "size": f.size or 0} for f in files][:500],
        }

    def start(self, repo_id: str, revision: str | None = None, allow_patterns: list[str] | None = None) -> dict:
        check_repo_id(repo_id)
        with self._lock:
            if repo_id in self._procs:
                return self.status(repo_id)
        est = self.estimate(repo_id, revision, allow_patterns)
        mdir = self.model_dir(repo_id)
        mdir.mkdir(parents=True, exist_ok=True)
        cmd = [sys.executable, "-m", "app.hf_download", repo_id, str(mdir)]
        if revision:
            cmd += ["--revision", revision]
        if allow_patterns:
            cmd += ["--allow-patterns", json.dumps(allow_patterns)]
        env = os.environ.copy()
        if self.s.hf_token:
            env["HF_TOKEN"] = self.s.hf_token
        with self._lock:
            if repo_id in self._procs:
                return self.status(repo_id)
            log = open(mdir / LOG_FILE, "ab")
            proc = subprocess.Popen(cmd, cwd=BACKEND_DIR, stdout=log, stderr=subprocess.STDOUT, env=env)
            log.close()
            self._procs[repo_id] = proc
            self._update_meta(
                repo_id,
                repo_id=repo_id,
                revision=revision or est["sha"],
                allow_patterns=allow_patterns,
                status="downloading",
                total_bytes=est["total_bytes"],
                num_files=est["num_files"],
                pid=proc.pid,
                started_at=time.time(),
                finished_at=None,
                cancelled=False,
            )
        threading.Thread(target=self._watch, args=(repo_id, proc), daemon=True).start()
        return self.status(repo_id)

    def _watch(self, repo_id: str, proc: subprocess.Popen) -> None:
        rc = proc.wait()
        with self._lock:
            if self._procs.get(repo_id) is proc:
                del self._procs[repo_id]
            if not self.model_dir(repo_id).exists():
                return
            meta = self.get_meta(repo_id) or {}
            status = "complete" if rc == 0 else ("cancelled" if meta.get("cancelled") else "failed")
            self._update_meta(repo_id, status=status, returncode=rc, finished_at=time.time(), pid=None)

    def cancel(self, repo_id: str) -> dict:
        with self._lock:
            proc = self._procs.get(repo_id)
            if not proc:
                raise HTTPException(409, "Không có tiến trình tải nào đang chạy cho model này.")
            self._update_meta(repo_id, cancelled=True)
            proc.terminate()
        try:
            proc.wait(timeout=15)
        except subprocess.TimeoutExpired:
            proc.kill()
        return self.status(repo_id)

    def delete(self, repo_id: str) -> None:
        with self._lock:
            proc = self._procs.pop(repo_id, None)
        if proc:
            proc.kill()
            proc.wait(timeout=15)
        mdir = self.model_dir(repo_id)
        if not mdir.exists():
            raise HTTPException(404, "Model chưa được clone.")
        shutil.rmtree(mdir)

    def status(self, repo_id: str) -> dict:
        meta = self.get_meta(repo_id)
        if meta is None:
            return {"repo_id": repo_id, "status": "not_downloaded"}
        mdir = self.model_dir(repo_id)
        downloaded = dir_size(mdir)
        total = meta.get("total_bytes") or 0
        out = dict(meta)
        out.update(
            path=str(mdir),
            downloaded_bytes=downloaded,
            progress=min(1.0, downloaded / total) if total else (1.0 if meta.get("status") == "complete" else 0.0),
        )
        if meta.get("status") in ("failed", "interrupted", "cancelled"):
            out["log_tail"] = tail_file(mdir / LOG_FILE, 4000)
        return out

    def list_local(self) -> list[dict]:
        items = []
        for meta_path in sorted(self.s.models_dir.glob(f"*/{META_FILE}")):
            meta = read_json(meta_path, {})
            if meta.get("repo_id"):
                items.append(self.status(meta["repo_id"]))
        return items
