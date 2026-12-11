import os
import shlex
import shutil
import signal
import subprocess
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Literal

from fastapi import HTTPException
from pydantic import BaseModel, Field

from .catalog import Catalog
from .config import Settings
from .datasets import DatasetManager
from .downloads import DownloadManager
from .utils import check_name, pid_alive, read_json, tail_file, write_json

FT_MODEL_NAMES = ("wan", "ltx_video", "hunyuan_video", "cogvideox")
FLOW_MATCHING_MODELS = {"wan", "ltx_video", "hunyuan_video"}
DEFAULT_TARGET_MODULES = {
    "wan": "blocks.*(to_q|to_k|to_v|to_out.0)",
    "ltx_video": "transformer_blocks.*(to_q|to_k|to_v|to_out.0)",
    "hunyuan_video": "(transformer_blocks|single_transformer_blocks).*(to_q|to_k|to_v|to_out.0)",
    "cogvideox": "transformer_blocks.*(to_q|to_k|to_v|to_out.0)",
}


class TrainParams(BaseModel):
    run_name: str
    repo_id: str
    dataset: str
    model_name: Literal["wan", "ltx_video", "hunyuan_video", "cogvideox"] | None = None
    training_type: Literal["lora", "full-finetune"] = "lora"
    id_token: str | None = None
    buckets: list[list[int]] | None = Field(None, description="[[frames, height, width], ...]")
    train_steps: int = Field(3000, ge=1)
    batch_size: int = Field(1, ge=1)
    gradient_accumulation_steps: int = Field(1, ge=1)
    lr: float = Field(5e-5, gt=0)
    lr_warmup_steps: int | None = Field(None, ge=0)
    rank: int = Field(32, ge=1)
    lora_alpha: int = Field(32, ge=1)
    target_modules: str | None = None
    checkpointing_steps: int = Field(500, ge=1)
    checkpointing_limit: int = Field(2, ge=1)
    num_gpus: int = Field(1, ge=1, le=16)
    gpu_ids: str = "0"
    seed: int = 42
    precomputation_items: int | None = Field(None, ge=1)
    report_to: Literal["none", "wandb"] = "none"
    validation_prompts: list[str] = []
    validation_steps: int = Field(500, ge=1)
    extra_args: str = ""


class RunManager:
    def __init__(self, settings: Settings, catalog: Catalog, downloads: DownloadManager, datasets: DatasetManager):
        self.s = settings
        self.catalog = catalog
        self.downloads = downloads
        self.datasets = datasets
        self._procs: dict[str, subprocess.Popen] = {}
        self._lock = threading.Lock()
        self._recover()

    def run_dir(self, name: str) -> Path:
        return self.s.runs_dir / check_name(name, "Tên run")

    def _recover(self) -> None:
        for p in self.s.runs_dir.glob("*/run.json"):
            meta = read_json(p, {})
            if meta.get("status") == "running" and not pid_alive(meta.get("pid")):
                meta["status"] = "interrupted"
                write_json(p, meta)

    # ---------- script generation ----------
    def _resolve(self, params: TrainParams) -> dict:
        check_name(params.run_name, "Tên run")
        entry = self.catalog.by_repo(params.repo_id) or {}
        ft = entry.get("finetune") or {}
        model_name = params.model_name or ft.get("model_name")
        if model_name not in FT_MODEL_NAMES:
            raise HTTPException(
                400,
                f"Model {params.repo_id} chưa có cấu hình finetrainers. Chọn model_name thủ công "
                f"({', '.join(FT_MODEL_NAMES)}) nếu nó có kiến trúc tương thích.",
            )
        status = self.downloads.status(params.repo_id)
        if status.get("status") != "complete":
            raise HTTPException(400, f"Model {params.repo_id} chưa clone xong (trạng thái: {status.get('status')}).")
        ds = self.datasets.info(params.dataset)
        if not ds.get("ok"):
            raise HTTPException(400, f"Dataset {params.dataset} chưa hợp lệ: {'; '.join(ds.get('warnings', []))}")
        buckets = params.buckets or ft.get("buckets") or [[49, 480, 832]]
        for b in buckets:
            if len(b) != 3 or any(int(x) <= 0 for x in b):
                raise HTTPException(400, f"Bucket không hợp lệ: {b} (cần [frames, height, width])")
        precompute = params.precomputation_items or max(1, ds["num_samples"] // params.num_gpus)
        return {
            "model_name": model_name,
            "model_path": status["path"],
            "dataset_path": ds["path"],
            "buckets": buckets,
            "target_modules": params.target_modules or ft.get("target_modules") or DEFAULT_TARGET_MODULES[model_name],
            "precomputation_items": precompute,
            "warmup": params.lr_warmup_steps if params.lr_warmup_steps is not None else min(100, params.train_steps // 10),
        }

    def build(self, params: TrainParams) -> dict:
        r = self._resolve(params)
        run_dir = self.run_dir(params.run_name)
        frames, height, width = r["buckets"][0]
        dataset_entry = {
            "data_root": r["dataset_path"],
            "dataset_type": "video",
            "video_resolution_buckets": r["buckets"],
            "reshape_mode": "bicubic",
            "remove_common_llm_caption_prefixes": True,
        }
        if params.id_token:
            dataset_entry["id_token"] = params.id_token
        training_json = {"datasets": [dataset_entry]}
        validation_json = None
        if params.validation_prompts:
            prefix = f"{params.id_token} " if params.id_token else ""
            validation_json = {
                "data": [
                    {
                        "caption": prefix + p.strip(),
                        "image_path": None,
                        "video_path": None,
                        "num_inference_steps": 50,
                        "height": height,
                        "width": width,
                        "num_frames": frames,
                    }
                    for p in params.validation_prompts
                    if p.strip()
                ]
            }

        q = shlex.quote
        args: list[str] = [
            f"--parallel_backend ptd --pp_degree 1 --dp_degree {params.num_gpus} --dp_shards 1 --cp_degree 1 --tp_degree 1",
            f"--model_name {r['model_name']}",
            f"--pretrained_model_name_or_path {q(r['model_path'])}",
            '--dataset_config "$RUN_DIR/training.json"',
            "--dataset_shuffle_buffer_size 10",
            f"--enable_precomputation --precomputation_items {r['precomputation_items']} --precomputation_once",
            "--dataloader_num_workers 0",
        ]
        if r["model_name"] in FLOW_MATCHING_MODELS:
            args.append("--flow_weighting_scheme logit_normal")
        args.append(
            f"--training_type {params.training_type} --seed {params.seed} --batch_size {params.batch_size} "
            f"--train_steps {params.train_steps}"
        )
        if params.training_type == "lora":
            args.append(f"--rank {params.rank} --lora_alpha {params.lora_alpha} --target_modules {q(r['target_modules'])}")
        args += [
            f"--gradient_accumulation_steps {params.gradient_accumulation_steps} --gradient_checkpointing",
            f"--checkpointing_steps {params.checkpointing_steps} --checkpointing_limit {params.checkpointing_limit}",
            "--enable_slicing --enable_tiling",
            f"--optimizer adamw --lr {params.lr:g} --lr_scheduler constant_with_warmup --lr_warmup_steps {r['warmup']} "
            "--lr_num_cycles 1",
            "--beta1 0.9 --beta2 0.99 --weight_decay 1e-4 --epsilon 1e-8 --max_grad_norm 1.0",
        ]
        if validation_json:
            args.append(f'--validation_dataset_file "$RUN_DIR/validation.json" --validation_steps {params.validation_steps}')
        args.append(
            f"--tracker_name {q('finetrainers-' + params.run_name)} --output_dir \"$RUN_DIR/output\" "
            f"--init_timeout 600 --nccl_timeout 600 --report_to {params.report_to}"
        )
        if params.extra_args.strip():
            args.append(params.extra_args.strip())

        body = " \\\n    ".join(args)
        script = f"""#!/usr/bin/env bash
# Generated by Video Model Manager at {datetime.now().isoformat(timespec="seconds")}
# Model: {params.repo_id} | Dataset: {params.dataset} | Type: {params.training_type}
set -euo pipefail

export WANDB_MODE="offline"
export TORCH_NCCL_ENABLE_MONITORING=0
export FINETRAINERS_LOG_LEVEL="INFO"
export CUDA_VISIBLE_DEVICES={q(params.gpu_ids)}
# export NCCL_P2P_DISABLE=1   # bật nếu dùng nhiều GPU consumer (RTX) bị treo NCCL

FINETRAINERS_DIR={q(str(self.s.finetrainers_dir))}
RUN_DIR={q(str(run_dir))}
NUM_GPUS={params.num_gpus}

cd "$FINETRAINERS_DIR"

torchrun --standalone --nnodes=1 --nproc_per_node=$NUM_GPUS \\
  --rdzv_backend c10d --rdzv_endpoint="localhost:0" \\
  train.py \\
    {body}

echo "==== TRAINING FINISHED ===="
"""
        return {"script": script, "training_json": training_json, "validation_json": validation_json, "resolved": r}

    def _check_runtime(self) -> str:
        if not (self.s.finetrainers_dir / "train.py").exists():
            raise HTTPException(
                400,
                f"Không tìm thấy finetrainers tại {self.s.finetrainers_dir}. Chạy scripts/setup_server.sh "
                "hoặc đặt biến FINETRAINERS_DIR.",
            )
        bash = shutil.which("bash")
        if not bash:
            raise HTTPException(500, "Không tìm thấy bash trên server.")
        return bash

    # ---------- run lifecycle ----------
    def create(self, params: TrainParams, script: str | None = None, start: bool = True) -> dict:
        built = self.build(params)
        run_dir = self.run_dir(params.run_name)
        if run_dir.exists():
            raise HTTPException(409, f"Run {params.run_name} đã tồn tại.")
        if start:
            self._check_runtime()
        run_dir.mkdir(parents=True)
        write_json(run_dir / "training.json", built["training_json"])
        if built["validation_json"]:
            write_json(run_dir / "validation.json", built["validation_json"])
        script_path = run_dir / "train.sh"
        script_path.write_text((script or built["script"]).replace("\r\n", "\n"), encoding="utf-8", newline="\n")
        script_path.chmod(0o755)
        write_json(
            run_dir / "run.json",
            {
                "name": params.run_name,
                "params": params.model_dump(),
                "status": "prepared",
                "created_at": time.time(),
            },
        )
        if start:
            return self.start(params.run_name)
        return self.info(params.run_name)

    def start(self, name: str) -> dict:
        run_dir = self.run_dir(name)
        meta = read_json(run_dir / "run.json")
        if meta is None:
            raise HTTPException(404, f"Không có run {name}")
        bash = self._check_runtime()
        with self._lock:
            if name in self._procs:
                raise HTTPException(409, "Run đang chạy.")
            log = open(run_dir / "train.log", "ab")
            log.write(f"\n===== START {datetime.now().isoformat(timespec='seconds')} =====\n".encode())
            log.flush()
            kwargs = {"start_new_session": True} if os.name != "nt" else {}
            proc = subprocess.Popen([bash, str(run_dir / "train.sh")], cwd=run_dir, stdout=log, stderr=subprocess.STDOUT, **kwargs)
            log.close()
            self._procs[name] = proc
            meta.update(status="running", pid=proc.pid, started_at=time.time(), finished_at=None, returncode=None, stopped=False)
            write_json(run_dir / "run.json", meta)
        threading.Thread(target=self._watch, args=(name, proc), daemon=True).start()
        return self.info(name)

    def _watch(self, name: str, proc: subprocess.Popen) -> None:
        rc = proc.wait()
        run_dir = self.run_dir(name)
        with self._lock:
            if self._procs.get(name) is proc:
                del self._procs[name]
            meta = read_json(run_dir / "run.json")
            if meta is None:
                return
            status = "completed" if rc == 0 else ("stopped" if meta.get("stopped") else "failed")
            meta.update(status=status, returncode=rc, finished_at=time.time(), pid=None)
            write_json(run_dir / "run.json", meta)

    def stop(self, name: str) -> dict:
        run_dir = self.run_dir(name)
        with self._lock:
            proc = self._procs.get(name)
            meta = read_json(run_dir / "run.json", {})
            pid = proc.pid if proc else meta.get("pid")
            if not pid or (not proc and not pid_alive(pid)):
                raise HTTPException(409, "Run không chạy.")
            meta["stopped"] = True
            write_json(run_dir / "run.json", meta)
            if os.name != "nt":
                try:
                    os.killpg(os.getpgid(pid), signal.SIGTERM)
                except ProcessLookupError:
                    pass
            elif proc:
                proc.terminate()
        if not proc:
            meta.update(status="stopped", pid=None, finished_at=time.time())
            write_json(run_dir / "run.json", meta)
        return self.info(name)

    def delete(self, name: str) -> None:
        run_dir = self.run_dir(name)
        if not run_dir.exists():
            raise HTTPException(404, f"Không có run {name}")
        if name in self._procs:
            raise HTTPException(409, "Hãy dừng run trước khi xoá.")
        shutil.rmtree(run_dir)

    def info(self, name: str) -> dict:
        run_dir = self.run_dir(name)
        meta = read_json(run_dir / "run.json")
        if meta is None:
            raise HTTPException(404, f"Không có run {name}")
        out_dir = run_dir / "output"
        outputs = sorted(p.name for p in out_dir.iterdir()) if out_dir.is_dir() else []
        return {**meta, "path": str(run_dir), "outputs": outputs}

    def logs(self, name: str, max_bytes: int = 64_000) -> str:
        return tail_file(self.run_dir(name) / "train.log", max_bytes)

    def script(self, name: str) -> str:
        p = self.run_dir(name) / "train.sh"
        if not p.exists():
            raise HTTPException(404, f"Không có run {name}")
        return p.read_text(encoding="utf-8")

    def list(self) -> list[dict]:
        return [self.info(p.parent.name) for p in sorted(self.s.runs_dir.glob("*/run.json"))]
