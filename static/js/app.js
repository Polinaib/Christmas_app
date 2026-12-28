const form = document.getElementById("upload-form");
const fileInput = document.getElementById("file");
const fileLabel = document.getElementById("file-label");
const dropzone = document.getElementById("dropzone");
const submitBtn = document.getElementById("submit-btn");
const defaultSubmitText = submitBtn ? submitBtn.textContent.trim() : "Проанализировать ёлку";
const resultSec = document.getElementById("result");
const statsPanel = document.getElementById("stats-panel");
const dominantPanel = document.getElementById("dominant-panel");

let selectedFile = null;

const COLOR_RU = {
  red: "красный",
  gold: "золотой",
  silver: "серебристый",
  blue: "синий",
  green: "зелёный",
  other: "другой",
};

const COLOR_GIFT = {
  red:    { box: "#7a1f2b", ribbon: "#d6a354", sparkle: "#d6a354" },
  gold:   { box: "#d6a354", ribbon: "#7a1f2b", sparkle: "#7a1f2b" },
  silver: { box: "#cfd6dc", ribbon: "#7a1f2b", sparkle: "#7a1f2b" },
  blue:   { box: "#2e4a7a", ribbon: "#d6a354", sparkle: "#d6a354" },
  green:  { box: "#1f3b2e", ribbon: "#d6a354", sparkle: "#d6a354" },
  other:  { box: "#8b4e2f", ribbon: "#f2e4d1", sparkle: "#f2e4d1" },
};

function setText(id, value) {
  const el = document.getElementById(id);
  if (el) el.textContent = value;
}

function shortFileName(name, max = 28) {
  if (!name || name.length <= max) return name;
  const dot = name.lastIndexOf(".");
  const ext = dot > 0 && name.length - dot <= 6 ? name.slice(dot) : "";
  const base = ext ? name.slice(0, dot) : name;

  const tailLen = 6;
  const headLen = Math.max(8, max - ext.length - tailLen - 1);
  const head = base.slice(0, headLen);
  const tail = base.slice(-tailLen);

  return `${head}…${tail}${ext}`;
}

function setFile(file) {
  if (!file) return;
  selectedFile = file;

  if (fileLabel) {
    const sizeKb = (file.size / 1024).toFixed(0);
    fileLabel.textContent = `${shortFileName(file.name)} (${sizeKb} КБ)`;
    fileLabel.title = `${file.name} (${sizeKb} КБ)`;
  }

  if (statsPanel) statsPanel.hidden = true;
  if (dominantPanel) dominantPanel.hidden = true;
  if (resultSec) resultSec.hidden = true;
}

if (fileInput) {
  fileInput.addEventListener("change", () => {
    const file = fileInput.files?.[0];
    if (file) setFile(file);
  });
}

if (dropzone) {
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
}

if (form) {
  form.addEventListener("submit", async (e) => {
    e.preventDefault();

    const file = selectedFile || fileInput?.files?.[0];
    if (!file) {
      alert("Сначала выберите фото ёлки.");
      return;
    }

    let slowTimer = null;

    if (submitBtn) {
      submitBtn.disabled = true;
      submitBtn.textContent = "Анализ...";
      slowTimer = setTimeout(() => {
        if (submitBtn) submitBtn.textContent = "Сервер просыпается...";
      }, 5000);
    }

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

      if (resultSec) {
        resultSec.hidden = false;
        resultSec.scrollIntoView({ behavior: "smooth", block: "start" });
      }
    } catch (err) {
      alert(err.message || "Не удалось выполнить запрос");
    } finally {
      if (slowTimer) clearTimeout(slowTimer);
      if (submitBtn) {
        submitBtn.disabled = false;
        submitBtn.textContent = defaultSubmitText;
      }
    }
  });
}

function setTier(key, count, density) {
  const valId = key === "mid" ? "tier-mid-val" : `tier-${key}-val`;
  const barId = key === "mid" ? "tier-mid-bar" : `tier-${key}-bar`;

  const val = document.getElementById(valId);
  const bar = document.getElementById(barId);
  if (!val || !bar) return;

  const d = Number(density || 0);
  val.textContent = `${count} · ${d.toFixed(1)}%`;
  const width = Math.min(100, Math.max(4, d * 2.2));
  bar.style.width = `${width}%`;
}

function renderReport(data) {
  const a = data.analysis || {};

  if (statsPanel) statsPanel.hidden = false;
  if (dominantPanel) dominantPanel.hidden = false;
  if (resultSec) resultSec.hidden = false;

  setText("count", a.toys_on_tree ?? 0);
  setText("total-detected", a.toys_total_detected ?? 0);

  setText("density-bbox", `${Number(a.density_bbox_percent ?? 0).toFixed(1)}%`);
  setText("density-crown", `${Number(a.density_crown_percent ?? 0).toFixed(1)}%`);

  setText("cv", Number(a.uniformity_cv ?? 0).toFixed(2));

  setText("tree-area", `${Number(a.density_bbox_percent ?? 0).toFixed(1)}%`);
  setText("toy-area", `${a.toys_on_tree ?? 0} шт.`);

  setText("status-banner", a.status || "—");

  const t = a.tiers || {};
  if (t.top) setTier("top", t.top.count ?? 0, t.top.tier_density_percent ?? 0);
  if (t.middle) setTier("mid", t.middle.count ?? 0, t.middle.tier_density_percent ?? 0);
  if (t.bottom) setTier("bot", t.bottom.count ?? 0, t.bottom.tier_density_percent ?? 0);

  const s = a.size_stats || {};
  setText("size-small", s.small ?? 0);
  setText("size-medium", s.medium ?? 0);
  setText("size-large", s.large ?? 0);

  const avgToyValue =
    typeof s.avg_toy_size_percent === "number"
      ? `${s.avg_toy_size_percent.toFixed(1)}%`
      : `${Number(s.avg_toy_area_percent ?? 0).toFixed(1)}%`;
  setText("avg-toy", avgToyValue);

  const cs = a.color_stats;
  const giftBox = document.getElementById("gift-box");
  const badge = document.getElementById("dominant-color-badge");
  const shareEl = document.getElementById("dominant-color-share");
  const colorList = document.getElementById("color-list");

  if (cs) {
    const domKey = cs.dominant_color || "other";
    const domRu = COLOR_RU[domKey] || cs.dominant_color_ru || "другой";
    const gift = COLOR_GIFT[domKey] || COLOR_GIFT.other;

    if (giftBox) {
      giftBox.dataset.color = domKey;
      giftBox.style.setProperty("--gift-box", gift.box);
      giftBox.style.setProperty("--gift-ribbon", gift.ribbon);
      giftBox.style.setProperty("--gift-sparkle", gift.sparkle);
    }

    if (badge) {
      badge.textContent = `Преобладает: ${domRu}`;
      badge.style.background = gift.box;
      badge.style.color = (domKey === "gold" || domKey === "silver") ? "#3d2a1a" : "#fff";
    }

    if (shareEl) {
      shareEl.textContent = `${Number(cs.dominant_color_share ?? 0).toFixed(1)}%`;
    }

    if (colorList) {
      colorList.innerHTML = "";
      const entries = Object.entries(cs.by_color || {})
        .filter(([, count]) => count > 0)
        .sort((x, y) => y[1] - x[1]);

      for (const [key, count] of entries) {
        const chip = document.createElement("span");
        chip.className = "color-chip";
        chip.textContent = `${COLOR_RU[key] || key}: ${count}`;
        colorList.appendChild(chip);
      }
    }
  }

  const preview = document.getElementById("preview");
  if (preview) {
    preview.src = `data:image/jpeg;base64,${data.image}`;
  }
}