import os
from dataclasses import dataclass, field
from pathlib import Path


def _env_path(name: str, default: str) -> Path:
    return Path(os.getenv(name, default)).expanduser().resolve()


@dataclass
class Settings:
    data_dir: Path = field(default_factory=lambda: _env_path("VM_DATA_DIR", "./workspace"))
    finetrainers_dir: Path = field(default_factory=lambda: _env_path("FINETRAINERS_DIR", "/opt/finetrainers"))
    admin_token: str = field(default_factory=lambda: os.getenv("ADMIN_TOKEN", ""))
    hf_token: str | None = field(default_factory=lambda: os.getenv("HF_TOKEN") or None)

    @property
    def models_dir(self) -> Path:
        return self.data_dir / "models"

    @property
    def datasets_dir(self) -> Path:
        return self.data_dir / "datasets"

    @property
    def runs_dir(self) -> Path:
        return self.data_dir / "runs"

    def ensure_dirs(self) -> None:
        for d in (self.models_dir, self.datasets_dir, self.runs_dir):
            d.mkdir(parents=True, exist_ok=True)
