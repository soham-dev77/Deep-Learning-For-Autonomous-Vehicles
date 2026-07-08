const state = {
  currentJob: null,
  pollTimer: null,
};

const el = {
  gpuPill: document.querySelector("#gpuPill"),
  torchVersion: document.querySelector("#torchVersion"),
  visionVersion: document.querySelector("#visionVersion"),
  cudaOps: document.querySelector("#cudaOps"),
  latestJob: document.querySelector("#latestJob"),
  modelStatus: document.querySelector("#modelStatus"),
  datasetStatus: document.querySelector("#datasetStatus"),
  artifactStrip: document.querySelector("#artifactStrip"),
  detector: document.querySelector("#detector"),
  audio: document.querySelector("#audio"),
  runSample: document.querySelector("#runSample"),
  runUpload: document.querySelector("#runUpload"),
  videoFile: document.querySelector("#videoFile"),
  fileName: document.querySelector("#fileName"),
  outputVideo: document.querySelector("#outputVideo"),
  emptyState: document.querySelector("#emptyState"),
  jobStatus: document.querySelector("#jobStatus"),
  downloadLink: document.querySelector("#downloadLink"),
  cancelJob: document.querySelector("#cancelJob"),
  logPanel: document.querySelector("#logPanel"),
};

async function api(path, options = {}) {
  const response = await fetch(path, options);
  if (!response.ok) {
    const payload = await response.json().catch(() => ({}));
    throw new Error(payload.detail || response.statusText);
  }
  return response.json();
}

async function refreshStatus() {
  const payload = await api("/api/status");
  const hardware = payload.hardware;
  el.gpuPill.textContent = hardware.cuda ? hardware.gpu : "CUDA unavailable";
  el.gpuPill.style.color = hardware.cuda ? "var(--accent)" : "var(--danger)";
  el.torchVersion.textContent = hardware.torch;
  el.visionVersion.textContent = hardware.torchvision;
  el.cudaOps.textContent = hardware.torchvision_cuda_ops ? "Ready" : "Check failed";
  el.cudaOps.style.color = hardware.torchvision_cuda_ops ? "var(--accent)" : "var(--danger)";
  renderReadiness(el.modelStatus, payload.models);
  renderReadiness(el.datasetStatus, payload.datasets);
  renderArtifacts(payload.artifacts);
}

function renderReadiness(container, items) {
  container.innerHTML = "";
  for (const item of items) {
    const row = document.createElement("div");
    row.className = "compact-item";
    row.title = item.path;
    row.innerHTML = `
      <span>${item.name}</span>
      <span class="dot ${item.ready ? "ready" : ""}"></span>
    `;
    container.appendChild(row);
  }
}

function renderArtifacts(items) {
  el.artifactStrip.innerHTML = "";
  for (const item of items) {
    const link = document.createElement("a");
    link.className = "artifact";
    link.href = item.url;
    link.target = "_blank";
    link.rel = "noreferrer";
    link.innerHTML = `${item.name}<span>${item.size_mb} MB</span>`;
    el.artifactStrip.appendChild(link);
  }
}

async function runSample() {
  setBusy(true);
  try {
    const job = await api("/api/jobs/sample", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        detector: el.detector.value,
        audio: el.audio.checked,
      }),
    });
    watchJob(job.id);
  } catch (error) {
    showError(error);
    setBusy(false);
  }
}

async function runUpload() {
  const file = el.videoFile.files[0];
  if (!file) {
    showError(new Error("Choose a video first."));
    return;
  }
  setBusy(true);
  const form = new FormData();
  form.append("detector", el.detector.value);
  form.append("audio", el.audio.checked ? "true" : "false");
  form.append("file", file);
  try {
    const job = await api("/api/jobs/upload", {
      method: "POST",
      body: form,
    });
    watchJob(job.id);
  } catch (error) {
    showError(error);
    setBusy(false);
  }
}

function watchJob(jobId) {
  state.currentJob = jobId;
  if (state.pollTimer) {
    clearInterval(state.pollTimer);
  }
  pollJob();
  state.pollTimer = setInterval(pollJob, 1200);
}

async function pollJob() {
  if (!state.currentJob) return;
  try {
    const job = await api(`/api/jobs/${state.currentJob}`);
    renderJob(job);
    if (["complete", "failed", "cancelled"].includes(job.status)) {
      clearInterval(state.pollTimer);
      state.pollTimer = null;
      setBusy(false);
      refreshStatus().catch(() => {});
    }
  } catch (error) {
    showError(error);
    setBusy(false);
  }
}

function renderJob(job) {
  el.latestJob.textContent = job.status;
  el.jobStatus.textContent = `${job.status} · ${job.detector}`;
  el.logPanel.textContent = job.logs.join("\n");
  el.logPanel.scrollTop = el.logPanel.scrollHeight;
  el.downloadLink.textContent = job.output_url ? "Open video" : "Waiting";
  el.downloadLink.href = job.output_url || "#";
  if (job.output_url && job.status === "complete") {
    el.emptyState.classList.add("hidden");
    el.outputVideo.src = `${job.output_url}?t=${Date.now()}`;
    el.outputVideo.load();
  }
}

function setBusy(isBusy) {
  el.runSample.disabled = isBusy;
  el.runUpload.disabled = isBusy;
}

function showError(error) {
  el.jobStatus.textContent = "Error";
  el.latestJob.textContent = "Error";
  el.logPanel.textContent = error.message;
}

async function cancelJob() {
  if (!state.currentJob) return;
  const job = await api(`/api/jobs/${state.currentJob}/cancel`, { method: "POST" });
  renderJob(job);
  setBusy(false);
}

el.runSample.addEventListener("click", runSample);
el.runUpload.addEventListener("click", runUpload);
el.cancelJob.addEventListener("click", cancelJob);
el.videoFile.addEventListener("change", () => {
  el.fileName.textContent = el.videoFile.files[0]?.name || "Choose a driving video";
});

refreshStatus().catch(showError);
