const fileInput = document.getElementById("fileInput");
const dropzone = document.getElementById("dropzone");
const selectBtn = document.getElementById("selectBtn");
const retryBtn = document.getElementById("retryBtn");
const newUploadBtn = document.getElementById("newUploadBtn");

const emptyState = document.getElementById("emptyState");
const rejectState = document.getElementById("rejectState");
const viewerState = document.getElementById("viewerState");

const qcBadge = document.getElementById("qcBadge");
const latencyBadge = document.getElementById("latencyBadge");
const privacyStatus = document.getElementById("privacyStatus");
const modelVersion = document.getElementById("modelVersion");

const baseImg = document.getElementById("baseImg");
const heatImg = document.getElementById("heatImg");
const opacitySlider = document.getElementById("opacitySlider");
const opacityVal = document.getElementById("opacityVal");
const leadLegend = document.getElementById("leadLegend");

const topCard = document.getElementById("topCard");
const topTitle = document.getElementById("topTitle");
const topMetrics = document.getElementById("topMetrics");
const barsContainer = document.getElementById("barsContainer");
const clinicalExplanation = document.getElementById("clinicalExplanation");
const rejectMessage = document.getElementById("rejectMessage");
const rejectReasons = document.getElementById("rejectReasons");

function openPicker() {
  fileInput.value = "";
  fileInput.click();
}

selectBtn.addEventListener("click", openPicker);
retryBtn.addEventListener("click", openPicker);
newUploadBtn.addEventListener("click", openPicker);

fileInput.addEventListener("change", (e) => {
  if (e.target.files && e.target.files[0]) {
    uploadFile(e.target.files[0]);
  }
});

dropzone.addEventListener("dragover", (e) => {
  e.preventDefault();
  dropzone.classList.add("dragover");
});

dropzone.addEventListener("dragleave", () => {
  dropzone.classList.remove("dragover");
});

dropzone.addEventListener("drop", (e) => {
  e.preventDefault();
  dropzone.classList.remove("dragover");
  if (e.dataTransfer.files && e.dataTransfer.files[0]) {
    uploadFile(e.dataTransfer.files[0]);
  }
});

opacitySlider.addEventListener("input", () => {
  const pct = opacitySlider.value;
  opacityVal.textContent = `${pct}%`;
  heatImg.style.opacity = String(Number(pct) / 100);
});

async function uploadFile(file) {
  qcBadge.className = "qc-badge qc-idle";
  qcBadge.textContent = "Analisando...";
  latencyBadge.textContent = "Processando...";

  const form = new FormData();
  form.append("file", file);

  try {
    const res = await fetch("/predict", { method: "POST", body: form });
    const data = await res.json();

    if (res.status === 422 || data.status === "rejected") {
      renderRejected(data);
      return;
    }
    if (!res.ok) {
      throw new Error(data.detail || "Falha ao processar ECG.");
    }
    renderApproved(data);
  } catch (err) {
    qcBadge.className = "qc-badge qc-fail";
    qcBadge.textContent = "Erro";
    latencyBadge.textContent = "Falha";
    alert(err.message);
  }
}

function renderRejected(data) {
  emptyState.classList.add("hidden");
  viewerState.classList.add("hidden");
  rejectState.classList.remove("hidden");

  qcBadge.className = "qc-badge qc-fail";
  qcBadge.textContent = `Rejeitada (score ${data.quality.quality_score.toFixed(2)})`;
  latencyBadge.textContent = `${data.latency_ms} ms`;
  privacyStatus.textContent = "LGPD: imagem descartada antes da inferência";

  rejectMessage.textContent = data.user_message;
  rejectReasons.innerHTML = "";
  (data.quality.reasons || []).forEach((r) => {
    const li = document.createElement("li");
    li.textContent = r;
    rejectReasons.appendChild(li);
  });
}

function renderApproved(data) {
  emptyState.classList.add("hidden");
  rejectState.classList.add("hidden");
  viewerState.classList.remove("hidden");

  qcBadge.className = "qc-badge qc-ok";
  qcBadge.textContent = `Aprovada — nitidez ${data.quality.sharpness.toFixed(2)} · grade OK`;
  latencyBadge.textContent = `${data.latency_ms} ms`;
  modelVersion.textContent = data.model_version;
  privacyStatus.textContent = `LGPD: PII redigida (${Math.round(data.privacy.redacted_area_ratio * 100)}% bordas) · leakage ${data.privacy.header_leakage_score}`;

  baseImg.src = data.images.redacted_ecg;
  heatImg.src = data.images.heatmap_overlay;
  heatImg.style.opacity = String(Number(opacitySlider.value) / 100);
  leadLegend.textContent = `Derivações destacadas: ${data.explainability.anatomical_summary}`;

  const top = data.top_finding;
  topCard.className = `top-card severity-${top.severity}`;
  topTitle.textContent = `${top.name}`;
  topMetrics.innerHTML = `
    <span>Prob. calibrada: <strong>${(top.probability * 100).toFixed(1)}%</strong></span>
    <span>Limiar clínico: <strong>${(top.threshold * 100).toFixed(0)}%</strong></span>
    <span>VPP: <strong>${(top.ppv * 100).toFixed(1)}%</strong></span>
    <span>VPN: <strong>${(top.npv * 100).toFixed(1)}%</strong></span>
  `;

  barsContainer.innerHTML = "";
  data.predictions.forEach((p) => {
    const pct = (p.probability * 100).toFixed(1);
    const row = document.createElement("div");
    row.className = "bar-row";
    row.innerHTML = `
      <div class="bar-head">
        <span><strong>${p.code}</strong> — ${p.name}</span>
        <span>${pct}% ${p.flagged ? "• acima do limiar" : ""}</span>
      </div>
      <div class="bar-track">
        <div class="bar-fill fill-${p.severity}" style="width: ${pct}%"></div>
      </div>
    `;
    barsContainer.appendChild(row);
  });

  clinicalExplanation.textContent = data.explainability.clinical_explanation;
}
