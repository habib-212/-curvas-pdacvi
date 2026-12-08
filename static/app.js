let statusCache = null;
let activeSession = null;
let activePlane = "ax";
let activeSlices = { ax: 0, cor: 0, sag: 0 };
let activeShape = [1, 1, 1];
let activeJobId = null;

function esc(s) {
  return String(s ?? "")
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;");
}

// Tab switching
document.querySelectorAll(".tab-btn").forEach((btn) => {
  btn.addEventListener("click", () => {
    document.querySelectorAll(".tab-btn").forEach((b) => b.classList.remove("active"));
    document.querySelectorAll(".tab-panel").forEach((p) => p.classList.remove("active"));
    btn.classList.add("active");
    document.getElementById(btn.dataset.tab).classList.add("active");
  });
});

async function refreshStatus() {
  const res = await fetch("/api/status");
  if (!res.ok) return;
  statusCache = await res.json();
  const hw = statusCache.hardware;

  document.getElementById("hwGpu").textContent = hw.gpu_name
    ? `${hw.gpu_name.replace("NVIDIA GeForce ", "")} (${Math.round(hw.vram_total_mb || 0)} MB)`
    : "CPU";
  document.getElementById("hwRam").textContent = `${hw.ram_used_gb}/${hw.ram_total_gb} GB`;
  document.getElementById("hwCpu").textContent = `${hw.cpu_percent.toFixed(0)}% (${hw.cpu_cores}T)`;
  document.getElementById("hwPatch").textContent = hw.patch_size.join("×");

  populateCasesDropdown();
  renderCheckpointDetails(document.getElementById("curveCkptSelect").value);
  renderEvalTable(document.getElementById("evalCkptSelect").value);
}

function populateCasesDropdown() {
  if (!statusCache) return;
  const dsName = document.getElementById("dsSelect").value;
  const caseSel = document.getElementById("caseSelect");
  const list = statusCache.datasets[dsName]?.cases || [];
  if (!list.length) {
    caseSel.innerHTML = `<option value="">(no cases found)</option>`;
    return;
  }
  const prev = caseSel.value;
  caseSel.innerHTML = list.map((c) => `<option value="${esc(c)}">${esc(c)}</option>`).join("");
  if (list.includes(prev)) caseSel.value = prev;
}

function renderCheckpointDetails(ckptName) {
  if (!statusCache) return;
  const ck = statusCache.checkpoints[ckptName];
  const calBox = document.getElementById("calCard");
  const chartBox = document.getElementById("trainChart");

  if (!ck || !ck.ready) {
    calBox.textContent = `No checkpoint found in ${ckptName} yet.`;
    chartBox.innerHTML = `<p class="muted small">Train a model in ${esc(ckptName)} to view curves.</p>`;
    return;
  }

  if (ck.calibration) {
    const c = ck.calibration;
    calBox.innerHTML = `Calibrated Temperature <strong>T* = ${c.temperature}</strong> • Val 5-Rater ECE: <strong>${c.val_ece_before}</strong> → <strong style="color:#34d399">${c.val_ece_after}</strong>`;
  } else {
    calBox.textContent = `Checkpoint ready (${ckptName}). Run step 3 to fit temperature T*.`;
  }

  const hist = ck.training_history?.history || [];
  if (!hist.length) {
    chartBox.innerHTML = `<p class="muted small">No training_history.json recorded.</p>`;
    return;
  }

  const w = 580, h = 190, pad = 28;
  const maxLoss = Math.max(0.5, ...hist.map((r) => r.train_loss));
  const lossPts = hist
    .map((r, i) => {
      const x = hist.length === 1 ? w / 2 : pad + (i / (hist.length - 1)) * (w - pad * 2);
      const y = h - pad - (r.train_loss / maxLoss) * (h - pad * 2);
      return `${x.toFixed(1)},${y.toFixed(1)}`;
    })
    .join(" ");

  const dscPts = hist
    .map((r, i) => {
      const x = hist.length === 1 ? w / 2 : pad + (i / (hist.length - 1)) * (w - pad * 2);
      const y = h - pad - Math.min(1, r.val_classic_dsc) * (h - pad * 2);
      return `${x.toFixed(1)},${y.toFixed(1)}`;
    })
    .join(" ");

  chartBox.innerHTML = `
    <svg viewBox="0 0 ${w} ${h}" width="100%" height="190">
      <line x1="${pad}" y1="${h - pad}" x2="${w - pad}" y2="${h - pad}" stroke="#25334d"/>
      <polyline fill="none" stroke="#f59e0b" stroke-width="2.4" points="${lossPts}" />
      <polyline fill="none" stroke="#06b6d4" stroke-width="2.4" points="${dscPts}" />
      <text x="${pad}" y="16" fill="#f59e0b" font-size="11">Train Loss</text>
      <text x="${pad + 90}" y="16" fill="#06b6d4" font-size="11">Val Classic DSC</text>
    </svg>`;
}

function renderEvalTable(ckptName) {
  if (!statusCache) return;
  const rows = statusCache.checkpoints[ckptName]?.eval_metrics || [];
  const wrap = document.getElementById("evalTableWrap");
  if (!rows.length) {
    wrap.innerHTML = `<p class="muted">No evaluation report found for <strong>${esc(ckptName)}</strong>. Run Evaluation in Tab 2.</p>`;
    return;
  }

  wrap.innerHTML = `
    <table class="data-tbl">
      <thead>
        <tr>
          <th>Case</th><th>Classic DSC</th><th>Thresh DSC</th><th>5-Rater ECE</th><th>Volume CRPS</th>
          <th>PORTA</th><th>SMV</th><th>AORTA</th><th>CELIAC</th><th>SMA</th><th>Mean VI</th>
        </tr>
      </thead>
      <tbody>
        ${rows
          .map(
            (r) => `
          <tr>
            <td><strong>${esc(r.case_id)}</strong></td>
            <td>${r.classic_dsc ?? "--"}</td>
            <td>${r.thresh_dsc ?? "--"}</td>
            <td>${r.multi_rater_ece ?? "--"}</td>
            <td>${r.volume_crps ?? "--"}</td>
            <td>${r.vi_porta ?? "--"}</td>
            <td>${r.vi_smv ?? "--"}</td>
            <td>${r.vi_aorta ?? "--"}</td>
            <td>${r.vi_celiac_trunk ?? "--"}</td>
            <td>${r.vi_sma ?? "--"}</td>
            <td><strong>${r.vi_mean_vi_wasserstein ?? "--"}</strong></td>
          </tr>`
          )
          .join("")}
      </tbody>
    </table>`;
}

function applyPredictionResult(data) {
  activeSession = data.session_id;
  activeShape = data.shape;
  activeSlices = { ...data.default_slices };

  document.getElementById("clinicalSummaryCard").classList.remove("hidden");
  document.getElementById("activeTitleBadge").textContent = data.title;
  document.getElementById("kpiLesionCount").textContent = `${data.lesion_count ?? 0}`;
  document.getElementById("kpiSoftVol").textContent = `${data.soft_volume_ml} mL`;
  document.getElementById("kpiBinVol").textContent = `${data.binary_volume_ml} mL`;
  document.getElementById("kpiEntropy").textContent = `${data.roi_entropy_bits} bits`;
  document.getElementById("kpiTime").textContent = `${data.metrics?.inference_s ?? "--"} s`;

  const lesionsWrap = document.getElementById("lesionsWrap");
  const lesions = data.lesions || [];
  if (lesions.length) {
    lesionsWrap.innerHTML =
      `<div class="small muted">Detected Pancreatic Cysts / Lesions (${data.lesion_count})</div>` +
      lesions
        .map(
          (l) => `
          <div class="lesion-card">
            <div class="lesion-top">
              <strong>Region #${l.id} — ${l.volume_ml} mL (${l.max_span_mm} mm)</strong>
              <button class="btn-jump" type="button" data-ax="${l.centroid_slices.ax}" data-cor="${l.centroid_slices.cor}" data-sag="${l.centroid_slices.sag}">Jump to Slice</button>
            </div>
            <div class="muted">${esc(l.appearance)}${l.mean_hu !== null ? ` • ${l.mean_hu} HU` : ""} • Conf ${l.mean_confidence_pct}%</div>
          </div>`
        )
        .join("");
    lesionsWrap.querySelectorAll(".btn-jump").forEach((btn) => {
      btn.addEventListener("click", () => {
        activeSlices = {
          ax: Number(btn.dataset.ax),
          cor: Number(btn.dataset.cor),
          sag: Number(btn.dataset.sag),
        };
        syncSliderAndRender();
      });
    });
  } else {
    lesionsWrap.innerHTML = `<div class="vi-row"><strong>Detected Cysts / Lesions</strong><span class="tag ok">0 detected</span></div>`;
  }

  const dlSeg = document.getElementById("dlSegLink");
  const dlProb = document.getElementById("dlProbLink");
  dlSeg.href = data.downloads.segmentation || "#";
  dlProb.href = data.downloads.confidence || "#";

  const viWrap = document.getElementById("viRiskWrap");
  const viEntries = Object.entries(data.vascular_risk || {});
  if (viEntries.length) {
    viWrap.innerHTML =
      `<div class="small muted">Vascular Invasion Assessment (Circumferential Contact)</div>` +
      viEntries
        .map(([vessel, info]) => {
          const cls = info.max_degrees >= 180 ? "danger" : info.max_degrees > 0 ? "warn" : "ok";
          return `
            <div class="vi-row">
              <strong>${esc(vessel)}</strong>
              <span>${info.max_degrees}° <span class="tag ${cls}">${esc(info.status)}</span></span>
            </div>`;
        })
        .join("");
  } else {
    viWrap.innerHTML = `<p class="small muted">Upload/case without vessel masks: probabilistic tumor volume &amp; `.concat(`uncertainty computed.</p>`);
  }

  document.getElementById("viewerPlaceholder").classList.add("hidden");
  document.getElementById("sliceImg").classList.remove("hidden");
  syncSliderAndRender();
}

function syncSliderAndRender() {
  if (!activeSession) return;
  const axis = { cor: 0, sag: 1, ax: 2 }[activePlane];
  const maxIdx = Math.max(0, activeShape[axis] - 1);
  const slider = document.getElementById("sliceSlider");
  slider.disabled = false;
  slider.max = String(maxIdx);
  const idx = Math.max(0, Math.min(maxIdx, activeSlices[activePlane] || 0));
  activeSlices[activePlane] = idx;
  slider.value = String(idx);
  document.getElementById("sliceIdxLabel").textContent = `${idx + 1} / ${maxIdx + 1}`;

  const heat = document.getElementById("heatSlider").value;
  const contour = document.getElementById("contourCheck").checked;
  const vessels = document.getElementById("vesselsCheck").checked;
  document.getElementById("sliceImg").src =
    `/api/viewer/${activeSession}/slice?plane=${activePlane}&idx=${idx}&heat_alpha=${heat}&show_contour=${contour}&show_vessels=${vessels}`;
}

document.getElementById("dsSelect").addEventListener("change", populateCasesDropdown);
document.getElementById("curveCkptSelect").addEventListener("change", (e) => renderCheckpointDetails(e.target.value));
document.getElementById("evalCkptSelect").addEventListener("change", (e) => renderEvalTable(e.target.value));

document.querySelectorAll(".plane-btn").forEach((btn) => {
  btn.addEventListener("click", () => {
    document.querySelectorAll(".plane-btn").forEach((b) => b.classList.remove("active"));
    btn.classList.add("active");
    activePlane = btn.dataset.plane;
    syncSliderAndRender();
  });
});

document.getElementById("sliceSlider").addEventListener("input", (e) => {
  activeSlices[activePlane] = Number(e.target.value);
  syncSliderAndRender();
});

document.getElementById("sliceStage").addEventListener("wheel", (e) => {
  if (!activeSession) return;
  e.preventDefault();
  const delta = e.deltaY > 0 ? 1 : -1;
  activeSlices[activePlane] = (activeSlices[activePlane] || 0) + delta;
  syncSliderAndRender();
});

["heatSlider", "contourCheck", "vesselsCheck"].forEach((id) => {
  document.getElementById(id).addEventListener("input", syncSliderAndRender);
  document.getElementById(id).addEventListener("change", syncSliderAndRender);
});

document.getElementById("runCaseBtn").addEventListener("click", async () => {
  const caseId = document.getElementById("caseSelect").value;
  if (!caseId) return;
  const btn = document.getElementById("runCaseBtn");
  const st = document.getElementById("inferStatus");
  btn.disabled = true;
  st.textContent = `Running 3D sliding-window inference on ${caseId}...`;
  try {
    const res = await fetch("/api/predict/case", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        dataset_name: document.getElementById("dsSelect").value,
        case_id: caseId,
        checkpoint_name: document.getElementById("ckptSelect").value,
        use_tta: document.getElementById("ttaCheck").checked,
      }),
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || "Inference failed");
    applyPredictionResult(data);
    st.textContent = `Done in ${data.metrics?.inference_s ?? "--"} s.`;
  } catch (err) {
    st.textContent = `Error: ${err.message}`;
  } finally {
    btn.disabled = false;
  }
});

document.getElementById("uploadForm").addEventListener("submit", async (e) => {
  e.preventDefault();
  const file = document.getElementById("ctFileInput").files[0];
  if (!file) return;
  const st = document.getElementById("inferStatus");
  const btn = document.getElementById("uploadBtn");
  btn.disabled = true;
  st.textContent = `Uploading & segmenting ${file.name}...`;
  try {
    const form = new FormData();
    form.append("file", file);
    form.append("checkpoint_name", document.getElementById("ckptSelect").value);
    form.append("use_tta", String(document.getElementById("ttaCheck").checked));
    const res = await fetch("/api/predict/upload", { method: "POST", body: form });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || "Upload failed");
    applyPredictionResult(data);
    st.textContent = `Segmented ${file.name} in ${data.metrics?.inference_s ?? "--"} s.`;
  } catch (err) {
    st.textContent = `Error: ${err.message}`;
  } finally {
    btn.disabled = false;
  }
});

document.querySelectorAll(".job-btn").forEach((btn) => {
  btn.addEventListener("click", async () => {
    const res = await fetch("/api/jobs/run", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        action: btn.dataset.action,
        dataset_name: document.getElementById("jobDataset").value,
        checkpoint_name: document.getElementById("jobCkpt").value,
        epochs: Number(document.getElementById("jobEpochs").value) || 4,
        fast_mode: document.getElementById("jobFastMode").checked,
      }),
    });
    const job = await res.json();
    activeJobId = job.job_id;
    document.getElementById("jobStatusBadge").textContent = job.status;
    document.getElementById("jobLogBox").textContent = job.logs.join("\n");
    pollJob();
  });
});

async function pollJob() {
  if (!activeJobId) return;
  const res = await fetch(`/api/jobs/${activeJobId}`);
  if (!res.ok) return;
  const job = await res.json();
  document.getElementById("jobStatusBadge").textContent = job.status;
  const box = document.getElementById("jobLogBox");
  box.textContent = job.logs.join("\n");
  box.scrollTop = box.scrollHeight;
  if (job.status === "running") {
    setTimeout(pollJob, 1500);
  } else {
    refreshStatus();
  }
}

refreshStatus();
setInterval(refreshStatus, 6000);
