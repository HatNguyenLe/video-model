import json
import os
import re
from pathlib import Path

from fastapi import HTTPException

REPO_ID_RE = re.compile(r"^[A-Za-z0-9][\w.-]{0,95}/[A-Za-z0-9][\w.-]{0,95}$")
NAME_RE = re.compile(r"^[A-Za-z0-9][\w.-]{0,63}$")


def check_repo_id(repo_id: str) -> str:
    if not REPO_ID_RE.match(repo_id) or ".." in repo_id:
        raise HTTPException(400, f"repo_id không hợp lệ: {repo_id}")
    return repo_id


def check_name(name: str, what: str = "tên") -> str:
    if not NAME_RE.match(name) or ".." in name:
        raise HTTPException(400, f"{what} không hợp lệ (chỉ dùng chữ, số, . _ -): {name}")
    return name


def repo_dir_name(repo_id: str) -> str:
    return repo_id.replace("/", "__")


def dir_size(path: Path) -> int:
    total = 0
    for root, _, files in os.walk(path):
        for f in files:
            try:
                total += os.path.getsize(os.path.join(root, f))
            except OSError:
                pass
    return total


def read_json(path: Path, default=None):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return default


def write_json(path: Path, data) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, path)


def tail_file(path: Path, max_bytes: int = 64_000) -> str:
    try:
        with open(path, "rb") as f:
            f.seek(0, os.SEEK_END)
            size = f.tell()
            f.seek(max(0, size - max_bytes))
            return f.read().decode("utf-8", errors="replace")
    except OSError:
        return ""


def pid_alive(pid: int | None) -> bool:
    # Used only to recover state after a server restart (Linux target).
    # On Windows os.kill(pid, 0) would terminate the process, so skip it.
    if not pid or os.name == "nt":
        return False
    try:
        os.kill(pid, 0)
    except OSError:
        return False
    return True
