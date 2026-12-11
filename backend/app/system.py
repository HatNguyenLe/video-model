import platform
import shutil
import subprocess

from .config import Settings


def gpu_info() -> list[dict]:
    exe = shutil.which("nvidia-smi")
    if not exe:
        return []
    try:
        out = subprocess.run(
            [exe, "--query-gpu=index,name,memory.total,memory.used,utilization.gpu", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=10,
            check=True,
        ).stdout
    except (subprocess.SubprocessError, OSError):
        return []
    gpus = []
    for line in out.strip().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) == 5:
            idx, name, total, used, util = parts
            gpus.append(
                {"index": int(idx), "name": name, "memory_total_mb": int(total), "memory_used_mb": int(used), "utilization": int(util)}
            )
    return gpus


def system_info(s: Settings) -> dict:
    disk = shutil.disk_usage(s.data_dir)
    return {
        "platform": platform.platform(),
        "python": platform.python_version(),
        "gpus": gpu_info(),
        "disk": {"path": str(s.data_dir), "total": disk.total, "used": disk.used, "free": disk.free},
        "finetrainers_dir": str(s.finetrainers_dir),
        "finetrainers_installed": (s.finetrainers_dir / "train.py").exists(),
        "hf_token_set": bool(s.hf_token),
        "auth_enabled": bool(s.admin_token),
    }
