"use strict";

const $ = (sel, root = document) => root.querySelector(sel);
const $$ = (sel, root = document) => [...root.querySelectorAll(sel)];
const esc = (v) => String(v ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[c]);
const enc = encodeURIComponent;

function fmtBytes(n) {
  if (!n) return "0 B";
  const u = ["B", "KB", "MB", "GB", "TB"];
  const i = Math.min(u.length - 1, Math.floor(Math.log(n) / Math.log(1024)));
  return `${(n / 1024 ** i).toFixed(i > 2 ? 1 : 0)} ${u[i]}`;
}
const fmtTime = (t) => (t ? new Date(t * 1000).toLocaleString() : "");

function toast(msg, isErr = false) {
  const el = document.createElement("div");
  el.textContent = msg;
  if (isErr) el.className = "err";
  $("#toast").appendChild(el);
  setTimeout(() => el.remove(), isErr ? 8000 : 4000);
}

// ---------------- API ----------------
const getToken = () => localStorage.getItem("vm_token") || "";

// Token passed as http://host/#token=... (printed by the run scripts) is stored and removed from the URL.
const hashToken = location.hash.match(/token=([^&]+)/);
if (hashToken) {
  localStorage.setItem("vm_token", decodeURIComponent(hashToken[1]));
  history.replaceState(null, "", location.pathname);
}

// In-page dialogs: window.prompt/confirm are blocked in embedded browsers (e.g. VS Code).
let loginPending = null;
function requestToken(message = "") {
  if (!loginPending) {
    loginPending = new Promise((resolve) => {
      $("#login-error").textContent = message;
      $("#login-token").value = "";
      $("#login").hidden = false;
      $("#login-token").focus();
      $("#login-form").onsubmit = (e) => {
        e.preventDefault();
        const t = $("#login-token").value.trim();
        if (!t) return;
        localStorage.setItem("vm_token", t);
        $("#login").hidden = true;
        loginPending = null;
        resolve();
      };
    });
  }
  return loginPending;
}

function confirmDialog(message, okLabel = "Đồng ý") {
  return new Promise((resolve) => {
    $("#confirm-msg").textContent = message;
    $("#confirm-ok").textContent = okLabel;
    $("#confirm").hidden = false;
    const done = (value) => {
      $("#confirm").hidden = true;
      resolve(value);
    };
    $("#confirm-ok").onclick = () => done(true);
    $("#confirm-cancel").onclick = () => done(false);
  });
}

async function api(path, opts = {}) {
  const init = { ...opts };
  if (opts.json !== undefined) init.body = JSON.stringify(opts.json);
  let res;
  for (;;) {
    const sent = getToken();
    const headers = { ...(opts.headers || {}) };
    if (sent) headers.Authorization = `Bearer ${sent}`;
    if (opts.json !== undefined) headers["Content-Type"] = "application/json";
    try {
      res = await fetch(path, { ...init, headers });
    } catch {
      $("#conn-banner").hidden = false;
      throw new Error("Không kết nối được server.");
    }
    $("#conn-banner").hidden = true;
    if (res.status !== 401) break;
    // Skip the dialog if another request already stored a newer token.
    if (sent === getToken()) await requestToken(sent ? "Token không đúng, hãy nhập lại." : "");
  }
  const ct = res.headers.get("content-type") || "";
  const data = ct.includes("application/json") ? await res.json() : await res.text();
  if (!res.ok) {
    let msg = data?.detail ?? data;
    if (Array.isArray(msg)) msg = msg.map((d) => `${(d.loc || []).join(".")}: ${d.msg}`).join("; ");
    throw new Error(typeof msg === "string" ? msg : JSON.stringify(msg));
  }
  return data;
}

async function guarded(fn) {
  try {
    return await fn();
  } catch (e) {
    toast(e.message, true);
  }
}

function statusBadge(status) {
  const map = {
    complete: "ok", completed: "ok", ready: "ok", running: "accent", downloading: "accent", prepared: "",
    failed: "err", interrupted: "warn", cancelled: "warn", stopped: "warn", not_downloaded: "",
  };
  const label = {
    complete: "đã clone", downloading: "đang tải", not_downloaded: "chưa clone", failed: "lỗi", cancelled: "đã huỷ",
    interrupted: "bị gián đoạn", ready: "sẵn sàng", running: "đang chạy", completed: "hoàn tất", stopped: "đã dừng", prepared: "đã tạo",
  };
  return `<span class="badge ${map[status] ?? ""}">${esc(label[status] ?? status)}</span>`;
}

function progressHtml(st) {
  if (st.status !== "downloading") return "";
  const pct = Math.round((st.progress || 0) * 100);
  return `<progress max="100" value="${pct}"></progress>
    <div class="muted">${pct}% — ${fmtBytes(st.downloaded_bytes)} / ${fmtBytes(st.total_bytes)}</div>`;
}

// ---------------- Tabs ----------------
const loaders = {};
let currentTab = "system";

function showTab(name) {
  currentTab = name;
  $$("#tabs button").forEach((b) => b.classList.toggle("active", b.dataset.tab === name));
  $$(".tab").forEach((s) => s.classList.toggle("active", s.id === `tab-${name}`));
  loaders[name]?.();
}
$$("#tabs button").forEach((b) => b.addEventListener("click", () => showTab(b.dataset.tab)));
$("#logout").addEventListener("click", () => {
  localStorage.removeItem("vm_token");
  toast("Đã xoá token đã lưu.");
  loaders[currentTab]?.();
});
$("#conn-retry").addEventListener("click", () => loaders[currentTab]?.());

// ---------------- System ----------------
loaders.system = () =>
  guarded(async () => {
    const s = await api("/api/system");
    const gpus = s.gpus.length
      ? s.gpus.map((g) => `<div class="card"><h3>GPU ${g.index}</h3><div>${esc(g.name)}</div>
          <div class="muted">VRAM: ${(g.memory_used_mb / 1024).toFixed(1)} / ${(g.memory_total_mb / 1024).toFixed(1)} GB — util ${g.utilization}%</div>
          <progress max="${g.memory_total_mb}" value="${g.memory_used_mb}"></progress></div>`).join("")
      : `<div class="card"><h3>GPU</h3><div class="muted">Không phát hiện GPU NVIDIA (nvidia-smi). Bạn vẫn có thể clone model và chuẩn bị dataset.</div></div>`;
    $("#system-info").innerHTML = `${gpus}
      <div class="card"><h3>Ổ đĩa</h3><div class="muted">${esc(s.disk.path)}</div>
        <div>Còn trống ${fmtBytes(s.disk.free)} / ${fmtBytes(s.disk.total)}</div>
        <progress max="${s.disk.total}" value="${s.disk.used}"></progress></div>
      <div class="card"><h3>Môi trường</h3>
        <div>finetrainers: ${s.finetrainers_installed ? '<span class="badge ok">đã cài</span>' : '<span class="badge warn">chưa cài</span>'}</div>
        <div class="muted">${esc(s.finetrainers_dir)}</div>
        <div>HF_TOKEN: ${s.hf_token_set ? '<span class="badge ok">đã đặt</span>' : '<span class="badge">chưa đặt</span>'}</div>
        <div>Xác thực API: ${s.auth_enabled ? '<span class="badge ok">bật</span>' : '<span class="badge err">TẮT</span>'}</div>
        <div class="muted">Python ${esc(s.python)} — ${esc(s.platform)}</div></div>`;
  });

// ---------------- Catalog ----------------
let catalogCache = [];

async function startDownload(repo_id, allow_patterns) {
  await guarded(async () => {
    const body = { repo_id };
    if (allow_patterns) body.allow_patterns = allow_patterns;
    const st = await api("/api/models/download", { method: "POST", json: body });
    toast(`Bắt đầu clone ${repo_id} (${fmtBytes(st.total_bytes)})`);
    loaders[currentTab]?.();
  });
}

async function estimate(repo_id, allow_patterns) {
  return guarded(async () => {
    const r = await api("/api/hub/estimate", { method: "POST", json: { repo_id, allow_patterns } });
    toast(`${repo_id}: ${r.num_files} file, ${fmtBytes(r.total_bytes)}${r.gated ? " (gated - cần HF_TOKEN)" : ""}`);
    return r;
  });
}

async function cancelDownload(repo_id) {
  await guarded(async () => {
    await api("/api/models/cancel", { method: "POST", json: { repo_id } });
    toast(`Đã huỷ tải ${repo_id}`);
    loaders[currentTab]?.();
  });
}

async function deleteModel(repo_id) {
  if (!(await confirmDialog(`Xoá toàn bộ file của ${repo_id} khỏi server?`, "Xoá"))) return;
  await guarded(async () => {
    await api(`/api/models?repo_id=${enc(repo_id)}`, { method: "DELETE" });
    toast(`Đã xoá ${repo_id}`);
    loaders[currentTab]?.();
  });
}

function goFinetune(repo_id) {
  showTab("finetune");
  setTimeout(() => ($("#ft-form [name=repo_id]").value = repo_id), 300);
}

function modelActions(repo_id, st, canFinetune) {
  const r = esc(repo_id);
  if (st.status === "downloading") return `<button class="small ghost" data-act="cancel" data-repo="${r}">Huỷ</button>`;
  if (st.status === "complete") {
    return `${canFinetune ? `<button class="small" data-act="finetune" data-repo="${r}">Fine-tune →</button>` : ""}
      <button class="small danger" data-act="delete" data-repo="${r}">Xoá</button>`;
  }
  const again = ["failed", "cancelled", "interrupted"].includes(st.status);
  return `<button class="small ghost" data-act="estimate" data-repo="${r}">Ước tính dung lượng</button>
    <button class="small" data-act="download" data-repo="${r}">${again ? "Tiếp tục clone" : "Clone"}</button>
    ${again ? `<button class="small danger" data-act="delete" data-repo="${r}">Xoá</button>` : ""}`;
}

function bindModelActions(root) {
  root.onclick = (e) => {
    const b = e.target.closest("button[data-act]");
    if (!b) return;
    const repo = b.dataset.repo;
    const entry = catalogCache.find((m) => m.repo_id === repo);
    const act = b.dataset.act;
    if (act === "download") startDownload(repo);
    else if (act === "estimate") estimate(repo, entry?.allow_patterns);
    else if (act === "cancel") cancelDownload(repo);
    else if (act === "delete") deleteModel(repo);
    else if (act === "finetune") goFinetune(repo);
  };
}

loaders.catalog = () =>
  guarded(async () => {
    catalogCache = await api("/api/catalog");
    const onlyFt = $("#only-ft").checked;
    $("#catalog-grid").innerHTML = catalogCache
      .filter((m) => !onlyFt || m.finetune)
      .map((m) => {
        const st = m.local;
        return `<div class="card">
          <h3>${esc(m.name)} ${m.recommended ? '<span class="badge ok">gợi ý</span>' : ""}</h3>
          <a class="repo" href="https://huggingface.co/${esc(m.repo_id)}" target="_blank" rel="noopener">${esc(m.repo_id)}</a>
          <div>${m.tasks.map((t) => `<span class="badge">${esc(t)}</span>`).join(" ")}
            ${m.finetune ? `<span class="badge accent">finetrainers: ${esc(m.finetune.model_name)}</span>` : '<span class="badge warn">cần trainer riêng</span>'}</div>
          <dl>
            <dt>Tham số</dt><dd>${esc(m.params)}</dd>
            <dt>Độ phân giải</dt><dd>${esc(m.resolution)}</dd>
            <dt>Giấy phép</dt><dd>${esc(m.license)}</dd>
            <dt>VRAM suy luận</dt><dd>~${esc(m.vram_inference_gb)} GB</dd>
            <dt>VRAM LoRA</dt><dd>~${esc(m.vram_lora_gb)} GB</dd>
          </dl>
          <div class="notes">${esc(m.notes)}</div>
          ${progressHtml(st)}
          <div class="actions">${statusBadge(st.status)} ${modelActions(m.repo_id, st, !!m.finetune)}</div>
        </div>`;
      })
      .join("");
  });
$("#only-ft").addEventListener("change", () => loaders.catalog());
bindModelActions($("#catalog-grid"));

// ---------------- HF Hub search ----------------
$("#hub-form").addEventListener("submit", (e) => {
  e.preventDefault();
  guarded(async () => {
    $("#hub-table").innerHTML = `<tr><td class="muted">Đang tìm...</td></tr>`;
    const items = await api(`/api/hub/search?q=${enc($("#hub-q").value)}&task=${enc($("#hub-task").value)}&limit=50`);
    $("#hub-table").innerHTML = `<tr><th>Repo</th><th>Task</th><th>Lượt tải</th><th>Likes</th><th>Tags</th><th>Trạng thái</th><th></th></tr>` +
      (items.length ? "" : `<tr><td colspan="7" class="muted">Không có kết quả.</td></tr>`) +
      items.map((m) => `<tr>
        <td><a href="https://huggingface.co/${esc(m.repo_id)}" target="_blank" rel="noopener">${esc(m.repo_id)}</a>
          ${m.in_catalog ? '<span class="badge ok">trong danh mục</span>' : ""}</td>
        <td>${esc(m.pipeline_tag)}</td><td>${(m.downloads ?? 0).toLocaleString()}</td><td>${m.likes ?? 0}</td>
        <td>${m.tags.map((t) => `<span class="badge">${esc(t)}</span>`).join(" ")}</td>
        <td>${statusBadge(m.local_status)}</td>
        <td><div class="actions">${modelActions(m.repo_id, { status: m.local_status }, false)}</div></td></tr>`).join("");
  });
});
bindModelActions($("#hub-table"));
$("#hub-direct-btn").addEventListener("click", async () => {
  const repo = $("#hub-direct").value.trim();
  if (!repo) return;
  const r = await estimate(repo);
  if (r && (await confirmDialog(`Clone ${r.repo_id}: ${r.num_files} file, ${fmtBytes(r.total_bytes)}?`, "Clone"))) startDownload(repo);
});

// ---------------- Local models ----------------
loaders.models = () =>
  guarded(async () => {
    const items = await api("/api/models");
    $("#models-table").innerHTML = `<tr><th>Repo</th><th>Trạng thái</th><th>Dung lượng</th><th>Đường dẫn</th><th></th></tr>` +
      (items.length ? "" : `<tr><td colspan="5" class="muted">Chưa clone model nào. Vào tab Danh mục để chọn.</td></tr>`) +
      items.map((m) => {
        return `<tr>
        <td>${esc(m.repo_id)}<div class="muted">rev ${esc((m.revision || "").slice(0, 10))}</div></td>
        <td>${statusBadge(m.status)}${progressHtml(m)}${m.log_tail ? `<div class="err-text">${esc(m.log_tail.slice(-600))}</div>` : ""}</td>
        <td>${fmtBytes(m.downloaded_bytes)}${m.total_bytes ? ` / ${fmtBytes(m.total_bytes)}` : ""}</td>
        <td><code>${esc(m.path)}</code></td>
        <td><div class="actions">${modelActions(m.repo_id, m, true)}</div></td></tr>`;
      }).join("");
  });
$("#models-refresh").addEventListener("click", () => loaders.models());
bindModelActions($("#models-table"));

// ---------------- Datasets ----------------
loaders.datasets = () =>
  guarded(async () => {
    const items = await api("/api/datasets");
    $("#ds-table").innerHTML = `<tr><th>Tên</th><th>Trạng thái</th><th>Định dạng</th><th>Mẫu</th><th>Dung lượng</th><th>Cảnh báo</th><th></th></tr>` +
      (items.length ? "" : `<tr><td colspan="7" class="muted">Chưa có dataset.</td></tr>`) +
      items.map((d) => `<tr>
        <td>${esc(d.name)}<div class="muted">${esc(d.source || "")}</div></td>
        <td>${d.status === "downloading" ? statusBadge("downloading") : statusBadge(d.ok ? "ready" : "failed")}</td>
        <td>${esc(d.format ?? "")}</td>
        <td>${d.num_samples ?? ""} <span class="muted">(${d.num_videos ?? 0} video, ${d.num_images ?? 0} ảnh)</span></td>
        <td>${fmtBytes(d.size_bytes)}</td>
        <td>${(d.warnings || []).map((w) => `<div class="err-text">${esc(w)}</div>`).join("")}
            ${d.log_tail ? `<div class="err-text">${esc(d.log_tail.slice(-600))}</div>` : ""}</td>
        <td><button class="small danger" data-ds="${esc(d.name)}">Xoá</button></td></tr>`).join("");
  });
$("#ds-refresh").addEventListener("click", () => loaders.datasets());
$("#ds-table").addEventListener("click", (e) => {
  const b = e.target.closest("button[data-ds]");
  if (!b) return;
  guarded(async () => {
    if (!(await confirmDialog(`Xoá dataset ${b.dataset.ds}?`, "Xoá"))) return;
    await api(`/api/datasets/${enc(b.dataset.ds)}`, { method: "DELETE" });
    loaders.datasets();
  });
});

$("#ds-upload").addEventListener("submit", (e) => {
  e.preventDefault();
  const form = e.target;
  const fd = new FormData(form);
  const bar = $("#ds-progress");
  const xhr = new XMLHttpRequest();
  xhr.open("POST", "/api/datasets/upload");
  if (getToken()) xhr.setRequestHeader("Authorization", `Bearer ${getToken()}`);
  bar.hidden = false;
  xhr.upload.onprogress = (ev) => ev.lengthComputable && (bar.value = (ev.loaded / ev.total) * 100);
  xhr.onload = () => {
    bar.hidden = true;
    let data = {};
    try { data = JSON.parse(xhr.responseText); } catch { /* ignore */ }
    if (xhr.status >= 200 && xhr.status < 300) {
      toast(`Đã tải lên dataset ${data.name}: ${data.num_samples} mẫu`);
      form.reset();
      loaders.datasets();
    } else if (xhr.status === 401) {
      requestToken(getToken() ? "Token không đúng, hãy nhập lại." : "").then(() => toast("Đã lưu token, hãy bấm Tải lên lại."));
    } else {
      toast(data.detail || `Lỗi tải lên (${xhr.status})`, true);
    }
  };
  xhr.onerror = () => { bar.hidden = true; toast("Lỗi mạng khi tải lên", true); };
  xhr.send(fd);
});

$("#ds-clone").addEventListener("submit", (e) => {
  e.preventDefault();
  const fd = new FormData(e.target);
  guarded(async () => {
    await api("/api/datasets/clone", { method: "POST", json: { name: fd.get("name"), repo_id: fd.get("repo_id") } });
    toast("Đang clone dataset...");
    e.target.reset();
    loaders.datasets();
  });
});

// ---------------- Fine-tune ----------------
loaders.finetune = () =>
  guarded(async () => {
    const [models, datasets] = await Promise.all([api("/api/models"), api("/api/datasets")]);
    if (!catalogCache.length) catalogCache = await api("/api/catalog");
    const sel = $("#ft-form [name=repo_id]");
    const prev = sel.value;
    const done = models.filter((m) => m.status === "complete");
    sel.innerHTML = done.length
      ? done.map((m) => {
          const ft = catalogCache.find((c) => c.repo_id === m.repo_id)?.finetune;
          return `<option value="${esc(m.repo_id)}">${esc(m.repo_id)}${ft ? ` (${esc(ft.model_name)})` : " (chọn kiến trúc thủ công)"}</option>`;
        }).join("")
      : `<option value="">— chưa có model nào clone xong —</option>`;
    if (prev) sel.value = prev;
    const dsel = $("#ft-form [name=dataset]");
    const dprev = dsel.value;
    const okDs = datasets.filter((d) => d.ok);
    dsel.innerHTML = okDs.length
      ? okDs.map((d) => `<option value="${esc(d.name)}">${esc(d.name)} (${d.num_samples} mẫu)</option>`).join("")
      : `<option value="">— chưa có dataset hợp lệ —</option>`;
    if (dprev) dsel.value = dprev;
  });

function readParams() {
  const fd = new FormData($("#ft-form"));
  const num = (k) => Number(fd.get(k));
  const buckets = String(fd.get("buckets") || "").trim();
  const p = {
    run_name: fd.get("run_name").trim(),
    repo_id: fd.get("repo_id"),
    dataset: fd.get("dataset"),
    model_name: fd.get("model_name") || null,
    training_type: fd.get("training_type"),
    id_token: fd.get("id_token").trim() || null,
    buckets: buckets ? buckets.split(";").map((b) => b.trim().split(/[x×, ]+/).map(Number)) : null,
    train_steps: num("train_steps"),
    lr: Number(fd.get("lr")),
    batch_size: num("batch_size"),
    gradient_accumulation_steps: num("gradient_accumulation_steps"),
    rank: num("rank"),
    lora_alpha: num("lora_alpha"),
    checkpointing_steps: num("checkpointing_steps"),
    num_gpus: num("num_gpus"),
    gpu_ids: fd.get("gpu_ids").trim(),
    report_to: fd.get("report_to"),
    validation_prompts: String(fd.get("validation_prompts") || "").split("\n").map((s) => s.trim()).filter(Boolean),
    extra_args: fd.get("extra_args") || "",
  };
  if (!p.run_name || !p.repo_id || !p.dataset) throw new Error("Cần nhập tên run, chọn model và dataset.");
  return p;
}

$("#ft-preview").addEventListener("click", () =>
  guarded(async () => {
    const built = await api("/api/runs/preview", { method: "POST", json: readParams() });
    $("#ft-script").value = built.script;
    $("#ft-training-json").textContent = JSON.stringify(built.training_json, null, 2);
    $("#ft-preview-box").hidden = false;
    $("#ft-script").scrollIntoView({ behavior: "smooth" });
  }),
);

async function createRun(start) {
  await guarded(async () => {
    const run = await api("/api/runs", { method: "POST", json: { params: readParams(), script: $("#ft-script").value, start } });
    toast(start ? `Đã khởi chạy ${run.name}` : `Đã tạo ${run.name}. Chạy tay: bash ${run.path}/train.sh`);
    $("#ft-preview-box").hidden = true;
    showTab("runs");
    openRun(run.name);
  });
}
$("#ft-create-start").addEventListener("click", () => createRun(true));
$("#ft-create-only").addEventListener("click", () => createRun(false));

// ---------------- Runs ----------------
let openRunName = null;

loaders.runs = () =>
  guarded(async () => {
    const items = await api("/api/runs");
    $("#runs-table").innerHTML = `<tr><th>Run</th><th>Model</th><th>Dataset</th><th>Trạng thái</th><th>Bắt đầu</th><th>Output</th><th></th></tr>` +
      (items.length ? "" : `<tr><td colspan="7" class="muted">Chưa có run nào.</td></tr>`) +
      items.map((r) => {
        const n = esc(r.name);
        const running = r.status === "running";
        return `<tr>
          <td>${n}<div class="muted">${esc(r.params?.training_type)} · ${esc(r.params?.train_steps)} steps</div></td>
          <td>${esc(r.params?.repo_id)}</td><td>${esc(r.params?.dataset)}</td>
          <td>${statusBadge(r.status)}${r.returncode != null ? ` <span class="muted">rc=${r.returncode}</span>` : ""}</td>
          <td>${fmtTime(r.started_at)}</td>
          <td>${(r.outputs || []).map((o) => `<div><code>${esc(o)}</code></div>`).join("")}</td>
          <td><div class="actions">
            <button class="small ghost" data-run="${n}" data-act="logs">Log</button>
            <button class="small ghost" data-run="${n}" data-act="script">Script</button>
            ${running ? `<button class="small danger" data-run="${n}" data-act="stop">Dừng</button>`
                      : `<button class="small" data-run="${n}" data-act="start">Chạy</button>
                         <button class="small danger" data-run="${n}" data-act="delete">Xoá</button>`}
          </div></td></tr>`;
      }).join("");
    if (openRunName) refreshLog();
  });
$("#runs-refresh").addEventListener("click", () => loaders.runs());

function openRun(name) {
  openRunName = name;
  $("#run-detail").hidden = false;
  $("#run-detail-title").textContent = `Log: ${name}`;
  refreshLog();
}

async function refreshLog() {
  if (!openRunName) return;
  await guarded(async () => {
    const text = await api(`/api/runs/${enc(openRunName)}/logs`);
    const el = $("#run-log");
    const atBottom = el.scrollTop + el.clientHeight >= el.scrollHeight - 30;
    el.textContent = text || "(chưa có log)";
    if (atBottom) el.scrollTop = el.scrollHeight;
  });
}

$("#runs-table").addEventListener("click", (e) => {
  const b = e.target.closest("button[data-run]");
  if (!b) return;
  const name = b.dataset.run;
  const act = b.dataset.act;
  guarded(async () => {
    if (act === "logs") return openRun(name);
    if (act === "script") {
      openRunName = null;
      $("#run-detail").hidden = false;
      $("#run-detail-title").textContent = `Script: ${name}`;
      $("#run-log").textContent = await api(`/api/runs/${enc(name)}/script`);
      return;
    }
    if (act === "stop" && !(await confirmDialog(`Dừng run ${name}?`, "Dừng"))) return;
    if (act === "delete") {
      if (!(await confirmDialog(`Xoá run ${name} (gồm cả checkpoint)?`, "Xoá"))) return;
      await api(`/api/runs/${enc(name)}`, { method: "DELETE" });
      if (openRunName === name) { openRunName = null; $("#run-detail").hidden = true; }
    } else {
      await api(`/api/runs/${enc(name)}/${act}`, { method: "POST" });
      if (act === "start") openRun(name);
    }
    loaders.runs();
  });
});

// ---------------- Polling ----------------
setInterval(() => {
  if (document.hidden || loginPending || !$("#conn-banner").hidden) return;
  if (currentTab === "runs" && $("#log-follow").checked) loaders.runs();
  if (currentTab === "catalog" && catalogCache.some((m) => m.local.status === "downloading")) loaders.catalog();
  if (currentTab === "models" && $("#models-table").innerHTML.includes("<progress")) loaders.models();
  if (currentTab === "datasets" && $("#ds-table").innerHTML.includes("đang tải")) loaders.datasets();
}, 3000);

loaders.system();
