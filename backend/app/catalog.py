import json
from pathlib import Path

CATALOG_PATH = Path(__file__).resolve().parent.parent / "catalog.json"


class Catalog:
    def __init__(self, path: Path = CATALOG_PATH):
        self.models: list[dict] = json.loads(path.read_text(encoding="utf-8"))["models"]

    def by_repo(self, repo_id: str) -> dict | None:
        return next((m for m in self.models if m["repo_id"].lower() == repo_id.lower()), None)
