"""Standalone downloader executed in a subprocess so that it can be cancelled safely."""
import argparse
import importlib.util
import json
import os

if importlib.util.find_spec("hf_transfer") is not None:
    os.environ.setdefault("HF_HUB_ENABLE_HF_TRANSFER", "1")

from huggingface_hub import snapshot_download  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("repo_id")
    p.add_argument("local_dir")
    p.add_argument("--revision", default=None)
    p.add_argument("--allow-patterns", default=None, help="JSON list")
    p.add_argument("--repo-type", default="model", choices=["model", "dataset"])
    a = p.parse_args()
    allow = json.loads(a.allow_patterns) if a.allow_patterns else None
    path = snapshot_download(
        repo_id=a.repo_id,
        repo_type=a.repo_type,
        local_dir=a.local_dir,
        revision=a.revision,
        allow_patterns=allow,
        token=os.getenv("HF_TOKEN") or None,
        max_workers=8,
    )
    print(f"DONE {path}", flush=True)


if __name__ == "__main__":
    main()
