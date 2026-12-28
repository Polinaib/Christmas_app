const form = document.getElementById("upload-form");
const fileInput = document.getElementById("file");
const fileLabel = document.getElementById("file-label");
const dropzone = document.getElementById("dropzone");
const submitBtn = document.getElementById("submit-btn");
const resultSec = document.getElementById("result");

let selectedFile = null;

function setFile(file) {
  if (!file) return;
  selectedFile = file;
  fileLabel.textContent = `${file.name} (${(file.size / 1024).toFixed(0)} КБ)`;
}

fileInput.addEventListener("change", () => {
  const file = fileInput.files?.[0];
  if (file) setFile(file);
});

["dragenter", "dragover"].forEach((ev) =>
  dropzone.addEventListener(ev, (e) => {
    e.preventDefault();
    dropzone.classList.add("dragover");
  })
);

["dragleave", "drop"].forEach((ev) =>
  dropzone.addEventListener(ev, (e) => {
    e.preventDefault();
    dropzone.classList.remove("dragover");
  })
);

dropzone.addEventListener("drop", (e) => {
  const file = e.dataTransfer?.files?.[0];
  if (file) setFile(file);
});

form.addEventListener("submit", async (e) => {
  e.preventDefault();

  const file = selectedFile || fileInput.files?.[0];
  if (!file) {
    alert("Сначала выберите фото ёлки.");
    return;
  }

  submitBtn.disabled = true;
  submitBtn.textContent = "Анализ...";

  try {
    const resp = await fetch("/detect", {
      method: "POST",
      headers: { "Content-Type": "application/octet-stream" },
      body: file,
    });

    if (!resp.ok) {
      const err = await resp.json().catch(() => ({}));
      throw new Error(err.detail || `Ошибка ${resp.status}`);
    }

    const data = await resp.json();
    renderReport(data);
    resultSec.hidden = false;
    resultSec.scrollIntoView({ behavior: "smooth", block: "start" });
  } catch (err) {
    alert(err.message || "Не удалось выполнить запрос");
  } finally {
    submitBtn.disabled = false;
    submitBtn.textContent = "Анализировать ёлку";
  }
});

function renderReport(data) {
  const a = data.analysis;

  document.getElementById("count").textContent = a.toys_on_tree;
  document.getElementById("total-detected").textContent = a.toys_total_detected;
  document.getElementById("density-bbox").textContent = `${a.density_bbox_percent.toFixed(1)}%`;
  document.getElementById("density-crown").textContent = `${a.density_crown_percent.toFixed(1)}%`;
  document.getElementById("cv").textContent = a.uniformity_cv.toFixed(2);
  document.getElementById("tree-area").textContent = `${Math.round(a.tree_area_bbox_px)} px²`;
  document.getElementById("toy-area").textContent = `${Math.round(a.toy_area_px)} px²`;

  const pill = document.getElementById("status-pill");
  pill.textContent = riskLabel(a.risk_level);
  pill.className = `status-pill ${a.risk_level}`;

  document.getElementById("status-banner").textContent = a.status;

  const t = a.tiers;
  setTier("top", t.top.count, t.top.tier_density_percent);
  setTier("mid", t.middle.count, t.middle.tier_density_percent);
  setTier("bot", t.bottom.count, t.bottom.tier_density_percent);

  document.getElementById("size-small").textContent = a.size_stats.small;
  document.getElementById("size-medium").textContent = a.size_stats.medium;
  document.getElementById("size-large").textContent = a.size_stats.large;
  document.getElementById("avg-toy").textContent = `${a.size_stats.avg_toy_area_percent}%`;

  document.getElementById("preview").src = `data:image/jpeg;base64,${data.image}`;
  document.getElementById("raw-json").textContent = JSON.stringify(data.analysis, null, 2);
}

function setTier(key, count, density) {
  const valId = key === "mid" ? "tier-mid-val" : `tier-${key}-val`;
  const barId = key === "mid" ? "tier-mid-bar" : `tier-${key}-bar`;
  const val = document.getElementById(valId);
  const bar = document.getElementById(barId);
  if (!val || !bar) return;

  val.textContent = `${count} · ${density.toFixed(1)}%`;
  const width = Math.min(100, Math.max(4, density * 2.2));
  bar.style.width = `${width}%`;
}

function riskLabel(level) {
  return {
    ok: "Сбалансировано",
    low: "Низкая плотность",
    uneven: "Неравномерно",
    overload: "Перегруз",
    no_toys: "Нет игрушек",
    no_tree: "Ёлка не найдена",
  }[level] || "Статус";
}