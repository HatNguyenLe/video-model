# Video Model Manager

Hệ thống có giao diện web để **chọn, clone và fine-tune model tạo video mã nguồn mở** trên server GPU.

- **Danh mục model** được chọn lọc sẵn (Wan 2.1/2.2, HunyuanVideo, LTX-Video, CogVideoX, Open-Sora 2.0) kèm VRAM ước tính, giấy phép, mức hỗ trợ fine-tune.
- **Tìm kiếm Hugging Face** (text-to-video / image-to-video / video-to-video) và clone bất kỳ repo nào.
- **Clone model** chạy nền, có tiến độ %, huỷ/tiếp tục (resume), xoá; ước tính dung lượng trước khi tải.
- **Dataset**: tải lên file zip hoặc clone dataset từ Hugging Face, tự kiểm tra định dạng.
- **Fine-tune** bằng [finetrainers](https://github.com/a-r-r-o-w/finetrainers) (LoRA hoặc full fine-tune): sinh `train.sh` từ form, cho phép sửa script trước khi chạy, xem log trực tiếp, dừng/chạy lại.
- Bảo vệ bằng `ADMIN_TOKEN` (bắt buộc khi mở ra mạng vì giao diện có quyền chạy lệnh trên server).

## Kiến trúc

```
Trình duyệt ──HTTP──> FastAPI (backend/app)
                       ├─ catalog.json           danh mục model
                       ├─ downloads.py  ──subprocess──> hf_download.py (snapshot_download)
                       ├─ datasets.py            upload zip / clone dataset / kiểm tra
                       ├─ training.py   ──subprocess──> bash train.sh ──> torchrun finetrainers/train.py
                       └─ system.py              nvidia-smi, dung lượng ổ đĩa
Dữ liệu (VM_DATA_DIR, mặc định /workspace trong Docker):
  models/<owner>__<repo>/      model đã clone (+ .vm_meta.json, .vm_download.log)
  datasets/<tên>/              dataset
  runs/<tên>/                  train.sh, training.json, validation.json, train.log, output/ (checkpoint, LoRA)
```

## Chọn model nào?

| Model | VRAM LoRA (ước tính) | Giấy phép | Fine-tune trong hệ thống |
|---|---|---|---|
| **Wan 2.1 T2V 1.3B** | ~24 GB | Apache-2.0 | ✅ `wan` — khuyến nghị để bắt đầu |
| **LTX-Video 2B** | ~24 GB | LTX Open Weights | ✅ `ltx_video` — nhanh nhất |
| Wan 2.1 T2V 14B | ~80 GB | Apache-2.0 | ✅ `wan` |
| HunyuanVideo 13B | ~80 GB | Tencent Hunyuan Community | ✅ `hunyuan_video` |
| CogVideoX 2B / 5B / 1.5 | 18–48 GB | Apache-2.0 / CogVideoX | ✅ `cogvideox` |
| Wan 2.2 TI2V 5B, A14B, Wan 2.1 I2V, Open-Sora 2.0 | 40–80 GB | Apache-2.0 | ⚠️ chỉ clone — huấn luyện bằng DiffSynth-Studio / musubi-tuner / repo gốc |

Model ngoài danh mục vẫn tạo run được nếu bạn chọn “Kiến trúc finetrainers” thủ công (ví dụ một bản fine-tune của Wan ở định dạng Diffusers → `wan`).

## Chạy thử trên máy Windows (local)

Dùng để xem danh mục, clone model và chuẩn bị dataset trước khi đưa lên server. **Bước training không chạy được trên Windows** (cần Linux + GPU NVIDIA đủ VRAM + finetrainers); ở local hãy dùng nút *Chỉ tạo* để sinh `train.sh`.

```powershell
powershell -ExecutionPolicy Bypass -File scripts\run_local.ps1            # mặc định cổng 8000
powershell -ExecutionPolicy Bypass -File scripts\run_local.ps1 -Port 8765 -NoBrowser
```

Lần đầu script tạo `.env` với `ADMIN_TOKEN` ngẫu nhiên, cài thư viện còn thiếu, rồi in ra đường dẫn dạng `http://127.0.0.1:8000/#token=...` — mở đường dẫn đó là đăng nhập sẵn. Nếu mở trang không kèm token, giao diện sẽ hiện form để nhập (lấy giá trị `ADMIN_TOKEN` trong `.env`). Server phải đang chạy thì giao diện mới dùng được; tắt cửa sổ PowerShell là server dừng.

## Triển khai lên server

Yêu cầu: Linux x86_64, GPU NVIDIA + driver ≥ 550, ổ đĩa trống ≥ 200 GB (model 14B ~ 60–120 GB).

### Cách 1 — Docker (khuyến nghị)

Cần Docker + [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html).

```bash
git clone https://github.com/HatNguyenLe/video-model.git && cd video-model
cp .env.example .env
sed -i "s/^ADMIN_TOKEN=.*/ADMIN_TOKEN=$(openssl rand -hex 24)/" .env   # rồi điền HF_TOKEN nếu cần
docker compose up -d --build
docker compose logs -f
```

Mở `http://<ip-server>:8000`, nhập `ADMIN_TOKEN` vào form đăng nhập (hoặc mở `http://<ip-server>:8000/#token=<ADMIN_TOKEN>`).

### Cách 2 — Cài trực tiếp (venv)

```bash
bash scripts/setup_server.sh     # tạo .venv, cài torch cu124 + finetrainers v0.2.0, tạo .env
tmux new -s vmm 'bash scripts/run_server.sh'
```

### CI/CD — tự deploy khi push lên `main`

Workflow `.github/workflows/deploy.yml` chạy test trước, sau đó SSH vào server, cập nhật mã nguồn và khởi động lại ứng dụng trong tmux. Server cần có checkout của repo tại `/www/wwwroot/website/video-model`, nhánh `main`, môi trường `.venv`, file `.env`, cùng `tmux` và `curl`. Tài khoản SSH dùng deploy cần quyền cập nhật thư mục dự án; nếu repo private, server cũng cần quyền đọc repo từ GitHub.

Nếu chỉ chạy giao diện trên server chưa có GPU, tạo môi trường ứng dụng (không cài gói huấn luyện GPU) như sau:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r backend/requirements.txt
[ -f .env ] || cp .env.example .env
```

Đặt một `ADMIN_TOKEN` riêng trong `.env` trước khi mở giao diện ra mạng. Chạy ứng dụng lần đầu bằng `bash scripts/run_server.sh`.

Trong **Settings → Secrets and variables → Actions**, tạo các repository secrets sau:

- `DEPLOY_HOST`: IP hoặc hostname của server.
- `DEPLOY_USER`: tài khoản SSH deploy.
- `DEPLOY_PORT`: cổng SSH (tuỳ chọn, mặc định `22`).
- `DEPLOY_SSH_KEY`: private key riêng dành cho GitHub Actions; thêm public key tương ứng vào `authorized_keys` của tài khoản deploy.
- `DEPLOY_KNOWN_HOSTS`: host key của server, xác minh fingerprint trước khi lưu.

Sau khi cấu hình secrets, push lên `main` để chạy tự động; có thể chạy thủ công từ tab **Actions**. Không lưu private key, `ADMIN_TOKEN` hoặc `.env` trong repository.

### Bảo mật

- Luôn đặt `ADMIN_TOKEN`. Giao diện có thể chạy script tuỳ ý trên server.
- Nên đặt sau reverse proxy có HTTPS (Caddy/Nginx) hoặc chỉ truy cập qua SSH tunnel: `ssh -L 8000:localhost:8000 user@server`.

## Quy trình fine-tune

1. **Danh mục model** → bấm *Ước tính dung lượng* → *Clone*. Theo dõi tại *Model đã clone*.
2. **Dataset** → tải lên zip theo một trong ba định dạng:
   - `clip1.mp4` + `clip1.txt` (caption cùng tên) — đơn giản nhất;
   - `prompt.txt` + `videos.txt` (mỗi dòng một mẫu, đường dẫn tương đối);
   - `metadata.csv` / `.json` / `.jsonl` (cột `file_name`, `caption`).

   Thử nhanh với dataset mẫu: clone `finetrainers/crush-smol`.
   Gợi ý: 20–100 clip, 2–5 giây, cùng phong cách; caption mô tả chi tiết; dùng *ID token* (ví dụ `MYSTYLE`) làm từ kích hoạt.
3. **Fine-tune** → điền form → *Xem trước script* → chỉnh nếu cần → *Tạo & chạy* (hoặc *Chỉ tạo* rồi tự chạy `bash workspace/runs/<tên>/train.sh` trong tmux).
4. **Runs** → xem log; LoRA và checkpoint nằm ở `workspace/runs/<tên>/output/`.

Tham số mặc định: LoRA rank 32, lr 5e-5, 3000 steps, bucket theo model (Wan: 49×480×832). Số frame nên có dạng 4k+1 (Wan/Hunyuan/LTX) hoặc 8k+1 / 16k+1 (CogVideoX / 1.5). Hết VRAM → giảm bucket (ví dụ `33x320x512`), thêm `--enable_model_cpu_offload` vào tham số bổ sung, hoặc chọn model nhỏ hơn.

> Lưu ý: run chạy dưới dạng tiến trình con của server. Khởi động lại container/server sẽ dừng run đang chạy (trạng thái chuyển thành `interrupted`; checkpoint vẫn còn, có thể thêm `--resume_from_checkpoint <step>` rồi chạy lại). Với run rất dài, có thể dùng *Chỉ tạo* và chạy script trong tmux.

## Cấu hình (biến môi trường)

| Biến | Mặc định | Ý nghĩa |
|---|---|---|
| `ADMIN_TOKEN` | (trống = không xác thực) | Token Bearer cho API/giao diện |
| `HF_TOKEN` | | Token Hugging Face cho repo gated/private |
| `VM_DATA_DIR` | `./workspace` (Docker: `/workspace`) | Nơi lưu models/datasets/runs |
| `FINETRAINERS_DIR` | `/opt/finetrainers` | Thư mục mã nguồn finetrainers |

Thêm model vào danh mục: sửa [backend/catalog.json](backend/catalog.json) (trường `finetune.model_name` ∈ `wan`, `ltx_video`, `hunyuan_video`, `cogvideox`; `allow_patterns` để chỉ tải một phần repo).

## Phát triển

```bash
cd backend
pip install -r requirements-dev.txt
python -m pytest -q
ADMIN_TOKEN=dev uvicorn app.main:create_app --factory --reload --port 8000
```

API docs: `http://localhost:8000/docs`.
Designed by Mansooho Ng