import io
import json
import os
import shutil
import sys
import time
import zipfile
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.config import Settings  # noqa: E402
from app.main import create_app  # noqa: E402

TOKEN = "secret-token"
H = {"Authorization": f"Bearer {TOKEN}"}


@pytest.fixture
def env(tmp_path):
    ft_dir = tmp_path / "finetrainers"
    ft_dir.mkdir()
    s = Settings(data_dir=tmp_path / "ws", finetrainers_dir=ft_dir, admin_token=TOKEN, hf_token=None)
    return TestClient(create_app(s)), s


def make_zip(files: dict[str, bytes]) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        for name, data in files.items():
            zf.writestr(name, data)
    return buf.getvalue()


def upload(client, name, files):
    return client.post(
        "/api/datasets/upload",
        data={"name": name},
        files={"file": ("d.zip", make_zip(files), "application/zip")},
        headers=H,
    )


def fake_cloned_model(s: Settings, repo_id: str):
    d = s.models_dir / repo_id.replace("/", "__")
    d.mkdir(parents=True)
    (d / ".vm_meta.json").write_text(json.dumps({"repo_id": repo_id, "status": "complete", "total_bytes": 0}))
    return d


def test_api_requires_token(env):
    client, _ = env
    assert client.get("/api/health").status_code == 200
    assert client.get("/api/system").status_code == 401
    assert client.get("/api/system", headers={"Authorization": "Bearer wrong"}).status_code == 401
    assert client.get("/api/system", headers=H).status_code == 200


def test_upload_caption_pair_dataset_flattens_and_validates(env):
    client, s = env
    r = upload(client, "style1", {"root/a.mp4": b"x", "root/a.txt": b"cap a", "root/b.mp4": b"y"})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["format"] == "caption_pair"
    assert body["num_samples"] == 1
    assert any("b.mp4" in w for w in body["warnings"])
    assert (s.datasets_dir / "style1" / "a.mp4").exists()


def test_upload_rejects_zip_slip(env):
    client, s = env
    r = upload(client, "evil", {"../../escape.txt": b"pwned"})
    assert r.status_code == 400
    assert not (s.datasets_dir / "evil").exists()
    assert not (s.data_dir / "escape.txt").exists()


def test_preview_requires_cloned_model(env):
    client, _ = env
    upload(client, "ds", {"a.mp4": b"x", "a.txt": b"cap"})
    r = client.post(
        "/api/runs/preview",
        json={"run_name": "r1", "repo_id": "Wan-AI/Wan2.1-T2V-1.3B-Diffusers", "dataset": "ds"},
        headers=H,
    )
    assert r.status_code == 400
    assert "chưa clone" in r.json()["detail"]


def test_preview_and_create_run_from_catalog_defaults(env):
    client, s = env
    repo = "Wan-AI/Wan2.1-T2V-1.3B-Diffusers"
    model_dir = fake_cloned_model(s, repo)
    upload(client, "ds", {"a.mp4": b"x", "a.txt": b"cap", "b.mp4": b"y", "b.txt": b"cap2"})
    params = {
        "run_name": "wan-test",
        "repo_id": repo,
        "dataset": "ds",
        "id_token": "MYSTYLE",
        "validation_prompts": ["a cat dancing"],
    }
    r = client.post("/api/runs/preview", json=params, headers=H)
    assert r.status_code == 200, r.text
    built = r.json()
    script = built["script"]
    assert "--model_name wan" in script
    assert "'blocks.*(to_q|to_k|to_v|to_out.0)'" in script
    assert str(model_dir) in script
    assert "--precomputation_items 2" in script
    assert "--flow_weighting_scheme logit_normal" in script
    assert "--validation_dataset_file" in script
    ds = built["training_json"]["datasets"][0]
    assert ds["id_token"] == "MYSTYLE"
    assert ds["video_resolution_buckets"] == [[49, 480, 832]]
    assert built["validation_json"]["data"][0]["caption"] == "MYSTYLE a cat dancing"

    r = client.post("/api/runs", json={"params": params, "script": "echo custom\r\n", "start": False}, headers=H)
    assert r.status_code == 200, r.text
    run_dir = s.runs_dir / "wan-test"
    assert (run_dir / "train.sh").read_bytes() == b"echo custom\n"
    assert json.loads((run_dir / "validation.json").read_text())["data"][0]["num_frames"] == 49
    assert client.get("/api/runs", headers=H).json()[0]["status"] == "prepared"
    assert client.post("/api/runs", json={"params": params, "start": False}, headers=H).status_code == 409


def test_cogvideox_full_finetune_omits_lora_and_flow_args(env):
    client, s = env
    repo = "zai-org/CogVideoX-2b"
    fake_cloned_model(s, repo)
    upload(client, "ds", {"a.mp4": b"x", "a.txt": b"cap"})
    r = client.post(
        "/api/runs/preview",
        json={"run_name": "cog", "repo_id": repo, "dataset": "ds", "training_type": "full-finetune", "num_gpus": 2},
        headers=H,
    )
    assert r.status_code == 200, r.text
    script = r.json()["script"]
    assert "--model_name cogvideox" in script
    assert "--target_modules" not in script
    assert "--flow_weighting_scheme" not in script
    assert "--dp_degree 2" in script
    assert "--precomputation_items 1" in script


def test_unknown_repo_requires_manual_model_name(env):
    client, s = env
    repo = "someone/custom-wan-finetune"
    fake_cloned_model(s, repo)
    upload(client, "ds", {"a.mp4": b"x", "a.txt": b"cap"})
    base = {"run_name": "c", "repo_id": repo, "dataset": "ds"}
    assert client.post("/api/runs/preview", json=base, headers=H).status_code == 400
    r = client.post("/api/runs/preview", json={**base, "model_name": "wan"}, headers=H)
    assert r.status_code == 200
    assert "--model_name wan" in r.json()["script"]


def test_create_with_start_fails_cleanly_without_finetrainers(env):
    client, s = env
    repo = "Wan-AI/Wan2.1-T2V-1.3B-Diffusers"
    fake_cloned_model(s, repo)
    upload(client, "ds", {"a.mp4": b"x", "a.txt": b"cap"})
    params = {"run_name": "r", "repo_id": repo, "dataset": "ds"}
    r = client.post("/api/runs", json={"params": params, "start": True}, headers=H)
    assert r.status_code == 400
    assert not (s.runs_dir / "r").exists()


@pytest.mark.skipif(os.name == "nt" or not shutil.which("bash"), reason="needs Linux bash")
def test_run_lifecycle_executes_script_and_captures_logs(env):
    client, s = env
    (s.finetrainers_dir / "train.py").write_text("")
    repo = "Wan-AI/Wan2.1-T2V-1.3B-Diffusers"
    fake_cloned_model(s, repo)
    upload(client, "ds", {"a.mp4": b"x", "a.txt": b"cap"})
    params = {"run_name": "live", "repo_id": repo, "dataset": "ds"}
    r = client.post("/api/runs", json={"params": params, "script": "echo hello-from-train\nexit 3\n"}, headers=H)
    assert r.status_code == 200, r.text
    for _ in range(50):
        info = client.get("/api/runs/live", headers=H).json()
        if info["status"] != "running":
            break
        time.sleep(0.1)
    assert info["status"] == "failed"
    assert info["returncode"] == 3
    assert "hello-from-train" in client.get("/api/runs/live/logs", headers=H).text


def test_invalid_names_rejected(env):
    client, _ = env
    assert client.get("/api/models/status", params={"repo_id": "../etc"}, headers=H).status_code == 400
    assert client.get("/api/datasets/..%2F..", headers=H).status_code in (400, 404)
