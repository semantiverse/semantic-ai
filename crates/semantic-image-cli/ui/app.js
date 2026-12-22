// semantic-image web UI. Talks to the same server: /v1/models (presets, defaults, status),
// /v1/ui/config and /v1/ui/generate (a server-sent event stream of the job's progress and
// images). Everything, including the API key and the generated images, lives in this page's
// memory only.
"use strict";

const $ = (id) => document.getElementById(id);

const state = {
  apiKey: "",
  config: null,
  models: [],
  runs: [], // submitted jobs not finished yet (queued or running)
  current: null, // the job the progress panel shows
  timer: null,
  jobSeq: 0,
  lastDefaults: { prompt: "", negative: "" }, // what applyDefaults last put in the fields
  history: [], // { id, url, params, seed, width, height, seconds }
  nextId: 1,
  refs: [], // reference images of the form, in order: { id, dataUrl } (memory only)
  nextRefId: 0,
  viewing: null, // the history item the image viewer shows
};

// ---------- API ----------

function headers(json) {
  const h = {};
  if (json) h["Content-Type"] = "application/json";
  if (state.apiKey) h["Authorization"] = "Bearer " + state.apiKey;
  return h;
}

async function apiError(resp) {
  try {
    const body = await resp.json();
    if (body && body.error) return body.error.message || JSON.stringify(body.error);
  } catch (_) { /* not JSON */ }
  return `HTTP ${resp.status}`;
}

async function loadConfig() {
  const resp = await fetch("/v1/ui/config");
  state.config = await resp.json();
  $("key-box").hidden = !state.config.auth_required;
  $("n").max = state.config.max_n;
  fillSelect($("sampler"), state.config.samplers);
  fillSelect($("scheduler"), state.config.schedulers);
  fillUpscale(state.config);
  const loras = state.config.loras || [];
  $("lora-box").hidden = loras.length === 0;
  for (const name of loras) {
    const opt = document.createElement("option");
    opt.value = name;
    opt.textContent = name;
    $("lora").appendChild(opt);
  }
}

async function loadModels() {
  if (state.config && state.config.auth_required && !state.apiKey) {
    showModelInfo("Enter the API key to load the models.");
    return;
  }
  const resp = await fetch("/v1/models", { headers: headers(false) });
  if (!resp.ok) {
    showModelInfo(await apiError(resp));
    return;
  }
  const body = await resp.json();
  const first = state.models.length === 0;
  const previous = currentPreset();
  state.models = Array.isArray(body.data) ? body.data : [];
  renderModelSelect();
  if (previous && state.models.some((p) => p.id === previous.id)) {
    selectPreset(previous.id);
  } else if (first) {
    applyDefaults();
  }
  updateModelInfo();
}

/// The catalog models, in /v1/models order, each with its modes (presets).
function modelGroups() {
  const groups = [];
  for (const p of state.models) {
    const key = p.model || p.id;
    let g = groups.find((x) => x.id === key);
    if (!g) {
      g = { id: key, name: p.model_name || key, presets: [] };
      groups.push(g);
    }
    g.presets.push(p);
  }
  return groups;
}

function groupStatus(g) {
  const states = g.presets.map((p) => p.status);
  if (states.includes("ready")) return "";
  if (states.includes("downloading")) return " (downloading)";
  if (states.includes("missing")) return " (not downloaded)";
  return " (unavailable)";
}

function renderModelSelect() {
  const select = $("model");
  const keep = select.value;
  select.textContent = "";
  for (const g of modelGroups()) {
    const opt = document.createElement("option");
    opt.value = g.id;
    opt.textContent = g.name + groupStatus(g);
    select.appendChild(opt);
  }
  if (keep && [...select.options].some((o) => o.value === keep)) select.value = keep;
  renderModeSelect();
}

function renderModeSelect() {
  const select = $("mode");
  const keep = select.value;
  select.textContent = "";
  const g = modelGroups().find((x) => x.id === $("model").value);
  if (!g) return;
  for (const p of g.presets) {
    const opt = document.createElement("option");
    opt.value = p.id;
    opt.textContent = (p.mode || p.id) + (p.default_mode ? " (default)" : "") + statusSuffix(p);
    opt.disabled = p.status === "failed";
    select.appendChild(opt);
  }
  if (keep && [...select.options].some((o) => o.value === keep)) {
    select.value = keep;
  } else {
    const def = g.presets.find((p) => p.default_mode && p.status !== "failed")
      || g.presets.find((p) => p.status !== "failed") || g.presets[0];
    select.value = def.id;
  }
}

/// Selects a preset by its id (`<model>-<mode>`).
function selectPreset(id) {
  const p = state.models.find((x) => x.id === id);
  if (!p) return;
  $("model").value = p.model || p.id;
  renderModeSelect();
  $("mode").value = p.id;
}

function statusSuffix(p) {
  if (p.status === "downloading") {
    const pct = p.download && p.download.percent != null ? ` ${p.download.percent}%` : "";
    return ` · downloading${pct}`;
  }
  if (p.status === "missing") return ` · not downloaded (${Number(p.download_gb || 0).toFixed(1)} GB)`;
  if (p.status === "failed") return " · unavailable";
  return "";
}

function currentPreset() {
  return state.models.find((p) => p.id === $("mode").value);
}

function showModelInfo(text) {
  $("model-info").textContent = text;
}

function updateModelInfo() {
  const p = currentPreset();
  const box = $("model-info");
  box.textContent = "";
  syncReferenceSection();
  syncMaskUi();
  if (!p) return;
  const badge = document.createElement("span");
  badge.className = "badge " + p.status;
  badge.textContent = p.status === "missing" ? "not downloaded" : p.status;
  box.appendChild(badge);
  const lines = [];
  if (p.model_description) lines.push(p.model_description);
  if (p.description) lines.push(p.description);
  if (p.dit) lines.push("Diffusion model: " + p.dit);
  if (p.inpaint) lines.push("Inpainting: give an init image and paint a mask over the area to repaint.");
  if (p.reference) {
    const r = p.reference;
    lines.push(`Reference images: up to ${r.max_images} (${r.recipe}; more than ${r.experimental_above} is experimental).`);
  }
  if (p.loras && p.loras.length) {
    lines.push("LoRA: " + p.loras.map((l) => `${l.file} × ${l.strength}`).join(", "));
  }
  if (p.status === "downloading" && p.download) {
    const d = p.download;
    const size = d.total ? ` of ${(d.total / 1e9).toFixed(1)} GB` : "";
    const done = d.percent != null ? d.percent + "%" : (d.downloaded / 1e9).toFixed(1) + " GB";
    lines.push(`Downloading ${d.file}: ${done}${size}`);
  }
  if (p.status === "missing") {
    lines.push(`Not downloaded yet (${Number(p.download_gb || 0).toFixed(1)} GB): the first generation downloads it, then runs.`);
  }
  if (p.status === "failed") lines.push("Unavailable: " + (p.error || "unknown error"));
  box.appendChild(document.createTextNode(lines.join("\n")));
}

/// The selected preset's defaults into the form.
function applyDefaults() {
  const m = currentPreset();
  if (!m || !m.defaults) return;
  const d = m.defaults;
  // The model's example prompt and negative prompt go into empty fields, or replace the
  // previous model's defaults if the user left them untouched; typed text is kept.
  for (const [id, key] of [["prompt", "prompt"], ["negative", "negative_prompt"]]) {
    const field = $(id);
    const current = field.value;
    if (current.trim() === "" || current === state.lastDefaults[id]) {
      field.value = d[key] || "";
      state.lastDefaults[id] = field.value;
    }
  }
  $("steps").value = d.steps;
  $("cfg").value = d.cfg;
  $("sampler").value = d.sampler;
  $("scheduler").value = d.scheduler;
  setSize(d.width, d.height);
}

function fillSelect(select, values) {
  select.textContent = "";
  for (const v of values) {
    const opt = document.createElement("option");
    opt.value = v;
    opt.textContent = v;
    select.appendChild(opt);
  }
}

function setSize(w, h) {
  $("width").value = w;
  $("height").value = h;
  const key = `${w}x${h}`;
  const known = [...$("size").options].some((o) => o.value === key);
  $("size").value = known ? key : "custom";
  syncUpscale();
}

// ---------- upscaling (Real-ESRGAN after decoding) ----------

/// The upscale factors and upscalers from /v1/ui/config into the form.
function fillUpscale(config) {
  const factors = config.upscale_factors || [];
  const ups = config.upscalers || [];
  $("upscale-box").hidden = factors.length === 0 || ups.length === 0;
  const select = $("upscale");
  for (const f of factors) {
    const opt = document.createElement("option");
    opt.value = `${f}x`;
    opt.textContent = `${f}×`;
    select.appendChild(opt);
  }
  syncUpscale();
}

/// The factor chosen in the form (1 for none).
function upscaleFactor() {
  const v = $("upscale").value;
  return v === "none" ? 1 : Number.parseInt(v, 10);
}

/// The upscaler choices for the factor (models whose scale it divides), the output size and
/// whether the model downloads first.
function syncUpscale() {
  if (!state.config) return;
  syncMaskUi();
  const factor = upscaleFactor();
  const ups = (state.config.upscalers || []).filter((u) => factor > 1 && u.scale % factor === 0);
  const select = $("upscale-model");
  // A new factor starts from its default upscaler; otherwise the choice is kept.
  const previous = state.upscaleFactorShown === factor ? select.value : "";
  state.upscaleFactorShown = factor;
  select.textContent = "";
  for (const u of ups) {
    const opt = document.createElement("option");
    opt.value = u.id;
    opt.textContent = u.name.replace(/^Real-ESRGAN /, "") + ((u.default_for || []).includes(factor) ? " (default)" : "");
    opt.title = u.description;
    select.appendChild(opt);
  }
  const fallback = ups.find((u) => (u.default_for || []).includes(factor)) || ups[0];
  if (ups.some((u) => u.id === previous)) select.value = previous;
  else if (fallback) select.value = fallback.id;
  select.hidden = factor === 1;
  const out = $("upscale-out");
  out.hidden = factor === 1;
  if (factor === 1) return;
  const w = Number($("width").value) * factor;
  const h = Number($("height").value) * factor;
  const chosen = ups.find((u) => u.id === select.value);
  const notes = [];
  const max = state.config.max_upscaled_side;
  if (max && Math.max(w, h) > max) notes.push(`too large: at most ${max} px per side`);
  if (chosen && !chosen.downloaded) notes.push("the upscaler downloads on first use");
  out.textContent = `Output ${w} × ${h}` + (notes.length ? ` (${notes.join("; ")})` : "");
  out.classList.toggle("warn", !!(max && Math.max(w, h) > max));
}

/// "512×512 → 1024×1024 (2×)" for a run's parameters.
function sizeLabel(p) {
  const size = p.size.replace("x", "×");
  if (!p.upscale) return size;
  const f = Number.parseInt(p.upscale, 10);
  const [w, h] = p.size.split("x").map(Number);
  return `${size} → ${w * f}×${h * f}`;
}

// ---------- form ----------

function readForm() {
  const params = {
    model: $("mode").value,
    prompt: $("prompt").value,
    size: `${$("width").value}x${$("height").value}`,
    steps: Number($("steps").value),
    cfg: Number($("cfg").value),
    n: Number($("n").value),
    sampler: $("sampler").value,
    scheduler: $("scheduler").value,
    // Live step previews in the progress stream.
    preview: true,
  };
  const negative = $("negative").value.trim();
  if (negative) params.negative_prompt = negative;
  if (!$("seed-random").checked) params.seed = Number($("seed").value);
  // A workflow preset keeps its own settings: only the prompt, seed and count are bound.
  if (currentPreset() && currentPreset().workflow) {
    const wf = { model: params.model, prompt: params.prompt, n: params.n, preview: true };
    if (params.seed !== undefined) wf.seed = params.seed;
    return wf;
  }
  if ($("eval-last").checked) params.eval_last_step = true;
  if ($("cache-on").checked) {
    params.cache = Number($("cache-threshold").value);
    if ($("cache-warmup").value !== "") params.cache_warmup = Number($("cache-warmup").value);
    if ($("cache-max").value !== "") params.cache_max_consecutive = Number($("cache-max").value);
  }
  if ($("lora").value) params.lora = `${$("lora").value}:${Number($("lora-strength").value)}`;
  if (upscaleFactor() > 1) {
    params.upscale = $("upscale").value;
    if ($("upscale-model").value) params.upscale_model = $("upscale-model").value;
  }
  if (referenceCap()) {
    params.reference_images = state.refs
      .filter((r) => r.dataUrl)
      .map((r) => (r.crop ? { image: r.dataUrl, crop: { ...r.crop } } : r.dataUrl));
  } else if (state.initImage) {
    params.init_image = state.initImage;
    const mask = exportMask();
    const edit = mask && inpaintEdit();
    // The inpaint LoRA always repaints from scratch: no strength.
    if (!edit) params.strength = Number($("strength").value);
    if (mask) {
      params.mask_image = mask;
      params.mask_blur = Number($("mask-blur").value);
      if (upscaleFactor() === 1 && $("inpaint-area").value !== "image") {
        params.inpaint_area = $("inpaint-area").value;
      }
      const mode = inpaintModeOf(currentPreset());
      if (mode) params.inpaint = edit ? "edit" : "mask";
      if (edit && mode !== currentPreset()) {
        // The inpainting mode with its own sampling (what the history then shows).
        const d = mode.defaults;
        Object.assign(params, {
          model: mode.id,
          steps: d.steps,
          cfg: d.cfg,
          sampler: d.sampler,
          scheduler: d.scheduler,
        });
      }
    }
  }
  return params;
}

/// Fills the form from a history item's parameters (with its own seed).
function reuse(item) {
  const p = item.params;
  selectPreset(p.model);
  updateModelInfo();
  $("prompt").value = p.prompt || "";
  $("negative").value = p.negative_prompt || "";
  $("upscale").value = p.upscale || "none";
  const [w, h] = p.size.split("x").map(Number);
  setSize(w, h);
  if (p.upscale_model) {
    $("upscale-model").value = p.upscale_model;
    syncUpscale();
  }
  $("steps").value = p.steps;
  $("cfg").value = p.cfg;
  $("n").value = 1;
  $("sampler").value = p.sampler;
  $("scheduler").value = p.scheduler;
  $("seed-random").checked = item.seed == null;
  $("seed").disabled = item.seed == null;
  if (item.seed != null) $("seed").value = item.seed;
  $("eval-last").checked = !!p.eval_last_step;
  $("cache-on").checked = p.cache != null;
  syncCache();
  if (p.cache != null) {
    $("cache-threshold").value = p.cache;
    $("cache-warmup").value = p.cache_warmup ?? "";
    $("cache-max").value = p.cache_max_consecutive ?? "";
  }
  if (p.lora) {
    const [name, strength] = p.lora.split(":");
    $("lora").value = name;
    $("lora-strength").value = strength ?? 1;
  } else {
    $("lora").value = "";
  }
  if (p.reference_images) {
    state.refs = p.reference_images.map((r) =>
      typeof r === "string"
        ? { id: ++state.nextRefId, dataUrl: r, crop: null }
        : { id: ++state.nextRefId, dataUrl: r.image, crop: r.crop ? { ...r.crop } : null },
    );
    syncReferenceSection();
  }
  if (p.init_image) {
    setInitImage(p.init_image, p.mask_image || null);
    $("strength").value = p.strength;
    $("strength-out").value = Number(p.strength).toFixed(2);
    if (p.mask_blur != null) {
      $("mask-blur").value = p.mask_blur;
      $("mask-blur-out").value = p.mask_blur;
    }
    if (p.inpaint) $("inpaint-method").value = p.inpaint;
    $("inpaint-area").value = p.inpaint_area || "image";
    if (p.strength == null) $("strength").value = 1;
    $("strength-out").value = Number($("strength").value).toFixed(2);
    syncMaskUi();
  } else {
    setInitImage(null);
  }
  window.scrollTo({ top: 0, behavior: "smooth" });
}

function syncCache() {
  const on = $("cache-on").checked;
  for (const id of ["cache-threshold", "cache-warmup", "cache-max"]) $(id).disabled = !on;
}

// ---------- reference images ----------

/// The selected mode's reference capability (`null` if it takes none).
function referenceCap() {
  const p = currentPreset();
  return (p && p.reference) || null;
}

/// Shows the reference section only for modes that take references (and hides img2img
/// there: the two do not combine).
function syncReferenceSection() {
  const cap = referenceCap();
  $("refs-section").hidden = !cap;
  $("init-box").hidden = !!cap;
  renderRefs();
}

function renderRefs() {
  const cap = referenceCap();
  const list = $("ref-list");
  list.textContent = "";
  state.refs.forEach((ref, i) => {
    const item = document.createElement("div");
    item.className = "ref-item";
    item.dataset.id = ref.id;
    // The thumbnail shows exactly the region used (the crop, or the whole image).
    const img = document.createElement("canvas");
    img.width = img.height = 176;
    img.setAttribute("aria-label", `Reference ${i + 1}${ref.crop ? " (cropped)" : ""}`);
    if (ref.dataUrl) drawThumb(img, ref);
    item.classList.toggle("cropped", !!ref.crop);
    const index = document.createElement("span");
    index.className = "ref-index";
    index.textContent = i + 1;
    const actions = document.createElement("div");
    actions.className = "ref-actions";
    const button = (label, title, enabled, action) => {
      const b = document.createElement("button");
      b.type = "button";
      b.textContent = label;
      b.title = title;
      b.setAttribute("aria-label", title);
      b.disabled = !enabled;
      b.addEventListener("click", action);
      actions.appendChild(b);
    };
    button("←", "Move earlier", i > 0, () => moveRef(i, -1));
    button("→", "Move later", i < state.refs.length - 1, () => moveRef(i, 1));
    button("✂", ref.crop ? "Change crop" : "Crop", !!ref.dataUrl, () => openCrop(ref));
    button("×", "Remove", true, () => {
      state.refs.splice(i, 1);
      renderRefs();
    });
    item.append(img, index, actions);
    list.appendChild(item);
  });
  const max = cap ? cap.max_images : 0;
  $("ref-count").textContent = cap ? `(${state.refs.length} of up to ${max})` : "";
  $("ref-experimental").hidden = !cap || state.refs.length <= cap.experimental_above;
  $("ref-file").disabled = !cap || state.refs.length >= max;
}

/// Draws the used region of a reference, scaled to cover the canvas.
function drawThumb(canvas, ref) {
  const image = new Image();
  image.onload = () => {
    const c = ref.crop || { x: 0, y: 0, width: image.naturalWidth, height: image.naturalHeight };
    const g = canvas.getContext("2d");
    const scale = Math.max(canvas.width / c.width, canvas.height / c.height);
    const w = canvas.width / scale;
    const h = canvas.height / scale;
    g.clearRect(0, 0, canvas.width, canvas.height);
    g.drawImage(image, c.x + (c.width - w) / 2, c.y + (c.height - h) / 2, w, h, 0, 0, canvas.width, canvas.height);
  };
  image.src = ref.dataUrl;
}

// ---------- crop ----------

const crop = { ref: null, rect: null, start: null };

function openCrop(ref) {
  crop.ref = ref;
  crop.rect = ref.crop ? { ...ref.crop } : null;
  const img = $("crop-img");
  img.onload = () => renderCrop();
  img.src = ref.dataUrl;
  $("crop-dialog").showModal();
  if (img.complete) renderCrop();
}

/// Natural pixels per displayed pixel.
function cropScale() {
  const img = $("crop-img");
  return img.naturalWidth / Math.max(1, img.clientWidth);
}

function renderCrop() {
  const box = $("crop-rect");
  const r = crop.rect;
  const img = $("crop-img");
  box.hidden = !r;
  if (r) {
    const k = cropScale();
    Object.assign(box.style, {
      left: `${r.x / k}px`, top: `${r.y / k}px`, width: `${r.width / k}px`, height: `${r.height / k}px`,
    });
  }
  const w = r ? r.width : img.naturalWidth;
  const h = r ? r.height : img.naturalHeight;
  const small = Math.min(w, h) < 64;
  const wide = Math.max(w, h) / Math.max(1, Math.min(w, h)) > 4;
  $("crop-size").textContent =
    `${r ? "Crop" : "Whole image"}: ${w}×${h}` +
    (small ? " — too small (at least 64 px per side)" : wide ? " — too narrow (at most 4:1)" : "");
  $("crop-apply").disabled = small || wide;
}

function cropPoint(e) {
  const rect = $("crop-img").getBoundingClientRect();
  const k = cropScale();
  const img = $("crop-img");
  const clamp = (v, max) => Math.min(Math.max(v, 0), max);
  return {
    x: Math.round(clamp((e.clientX - rect.left) * k, img.naturalWidth)),
    y: Math.round(clamp((e.clientY - rect.top) * k, img.naturalHeight)),
  };
}

function initCrop() {
  const stage = $("crop-stage");
  stage.addEventListener("pointerdown", (e) => {
    crop.start = cropPoint(e);
    stage.setPointerCapture(e.pointerId);
  });
  stage.addEventListener("pointermove", (e) => {
    if (!crop.start) return;
    const p = cropPoint(e);
    const x = Math.min(p.x, crop.start.x);
    const y = Math.min(p.y, crop.start.y);
    crop.rect = { x, y, width: Math.abs(p.x - crop.start.x), height: Math.abs(p.y - crop.start.y) };
    renderCrop();
  });
  const end = () => {
    crop.start = null;
    if (crop.rect && (crop.rect.width < 2 || crop.rect.height < 2)) crop.rect = null;
    renderCrop();
  };
  stage.addEventListener("pointerup", end);
  stage.addEventListener("pointercancel", end);
  $("crop-full").addEventListener("click", () => {
    crop.rect = null;
    renderCrop();
  });
  $("crop-cancel").addEventListener("click", () => $("crop-dialog").close());
  $("crop-apply").addEventListener("click", () => {
    if (crop.ref) crop.ref.crop = crop.rect ? { ...crop.rect } : null;
    $("crop-dialog").close();
    renderRefs();
  });
  $("crop-dialog").addEventListener("close", () => {
    crop.ref = null;
    $("crop-img").removeAttribute("src");
  });
}

function moveRef(i, delta) {
  const [ref] = state.refs.splice(i, 1);
  state.refs.splice(i + delta, 0, ref);
  renderRefs();
}

/// Adds files as reference images (data URLs in memory), up to the mode's maximum.
function addRefFiles(files) {
  const cap = referenceCap();
  if (!cap) return;
  const room = cap.max_images - state.refs.length;
  const take = [...files].slice(0, Math.max(0, room));
  if (files.length > take.length) {
    showError(`This mode takes at most ${cap.max_images} reference images.`);
  }
  for (const file of take) {
    const ref = { id: ++state.nextRefId, dataUrl: null, crop: null };
    state.refs.push(ref);
    const reader = new FileReader();
    reader.onload = () => {
      ref.dataUrl = reader.result;
      renderRefs();
    };
    reader.onerror = () => {
      state.refs = state.refs.filter((r) => r !== ref);
      renderRefs();
    };
    reader.readAsDataURL(file);
  }
  $("ref-file").value = "";
  renderRefs();
}

/// Sets the init image (or removes it with `null`); `mask` is an exported mask to restore
/// (a black-and-white data URL), else the mask starts empty.
function setInitImage(dataUrl, mask = null) {
  state.initImage = dataUrl;
  $("init-preview").hidden = !dataUrl;
  if (!dataUrl) $("init-file").value = "";
  const img = $("init-img");
  img.onload = () => resetMask(img.naturalWidth, img.naturalHeight, mask);
  img.src = dataUrl || "";
  if (!dataUrl) {
    resetMask(1, 1, null);
    if ($("mask-dialog").open) $("mask-dialog").close();
  }
}

// ---------- inpainting mask ----------

/// The mask is painted on a canvas over the init image (at most this many pixels on its
/// longer side; the server resizes it to the image).
const MASK_MAX_SIDE = 1536;
const MASK_COLOR = "rgb(255, 40, 80)";

function resetMask(width, height, restore) {
  const canvas = $("mask-canvas");
  const scale = Math.min(1, MASK_MAX_SIDE / Math.max(width, height));
  canvas.width = Math.max(1, Math.round(width * scale));
  canvas.height = Math.max(1, Math.round(height * scale));
  state.maskPainted = false;
  syncMaskUi();
  if (!restore) return;
  // An exported mask (white = repaint) back into strokes.
  const image = new Image();
  image.onload = () => {
    const g = canvas.getContext("2d");
    g.drawImage(image, 0, 0, canvas.width, canvas.height);
    const data = g.getImageData(0, 0, canvas.width, canvas.height);
    const px = data.data;
    let any = false;
    for (let i = 0; i < px.length; i += 4) {
      const v = px[i];
      px[i] = 255; px[i + 1] = 40; px[i + 2] = 80; px[i + 3] = v;
      any ||= v > 0;
    }
    g.putImageData(data, 0, 0);
    state.maskPainted = any;
    syncMaskUi();
  };
  image.src = restore;
}

/// The inpainting mode (the inpaint edit LoRA) of preset `p`'s model: `p` itself, another
/// mode of the model, or `null`.
function inpaintModeOf(p) {
  if (!p) return null;
  if (p.inpaint) return p;
  return state.models.find((q) => q.model === p.model && q.inpaint) || null;
}

/// Whether a masked request runs with the inpaint LoRA (the server picks the model's
/// inpainting mode for `inpaint=edit`).
function inpaintEdit() {
  const p = currentPreset();
  const mode = inpaintModeOf(p);
  if (!mode) return false;
  return p.inpaint || $("inpaint-method").value === "edit";
}

function syncMaskUi() {
  const painted = !!state.maskPainted;
  const p = currentPreset();
  const mode = inpaintModeOf(p);
  $("mask-blur-box").hidden = !painted;
  $("mask-clear").disabled = !painted;
  // Inpainting keeps the image's size (with upscaling the size fields still apply).
  const upscaled = state.config ? upscaleFactor() > 1 : false;
  const keepSize = painted && !upscaled;
  for (const id of ["size", "width", "height"]) $(id).disabled = keepSize;
  $("size-hint").hidden = !keepSize;
  $("inpaint-area-box").hidden = !keepSize;
  // A choice only when the selected mode is not the inpainting mode itself.
  $("inpaint-method-box").hidden = !painted || !mode || !!(p && p.inpaint);
  if (mode && p && !p.inpaint) {
    $("inpaint-method-hint").textContent =
      $("inpaint-method").value === "edit"
        ? `Runs ${mode.id}: best for adding or replacing objects; describe what should be in the masked area.`
        : "Re-samples the masked area with this mode (good for recoloring or restyling large areas).";
  }
  $("strength-box").hidden = painted ? inpaintEdit() : !!(p && p.inpaint);
}

function clearMask() {
  const canvas = $("mask-canvas");
  canvas.getContext("2d").clearRect(0, 0, canvas.width, canvas.height);
  state.maskPainted = false;
  syncMaskUi();
}

/// The painted mask as an opaque black-and-white PNG data URL (white = repaint), or `null`
/// without strokes.
function exportMask() {
  if (!state.maskPainted) return null;
  const src = $("mask-canvas");
  const px = src.getContext("2d").getImageData(0, 0, src.width, src.height).data;
  let any = false;
  for (let i = 3; i < px.length; i += 4) {
    if (px[i] > 0) { any = true; break; }
  }
  if (!any) return null;
  const out = document.createElement("canvas");
  out.width = src.width;
  out.height = src.height;
  const g = out.getContext("2d");
  g.drawImage(src, 0, 0);
  // The strokes' coverage in white, over black.
  g.globalCompositeOperation = "source-in";
  g.fillStyle = "#fff";
  g.fillRect(0, 0, out.width, out.height);
  g.globalCompositeOperation = "destination-over";
  g.fillStyle = "#000";
  g.fillRect(0, 0, out.width, out.height);
  return out.toDataURL("image/png");
}

function initMask() {
  const canvas = $("mask-canvas");
  let last = null;
  const point = (e) => {
    const r = canvas.getBoundingClientRect();
    return {
      x: ((e.clientX - r.left) / r.width) * canvas.width,
      y: ((e.clientY - r.top) / r.height) * canvas.height,
      scale: canvas.width / r.width,
    };
  };
  const stroke = (from, to) => {
    const g = canvas.getContext("2d");
    g.globalCompositeOperation = $("mask-erase").checked ? "destination-out" : "source-over";
    g.strokeStyle = MASK_COLOR;
    g.fillStyle = MASK_COLOR;
    g.lineCap = "round";
    g.lineJoin = "round";
    g.lineWidth = Number($("mask-brush").value) * to.scale;
    g.beginPath();
    if (from) {
      g.moveTo(from.x, from.y);
      g.lineTo(to.x, to.y);
      g.stroke();
    } else {
      g.arc(to.x, to.y, g.lineWidth / 2, 0, Math.PI * 2);
      g.fill();
    }
    if (!$("mask-erase").checked && !state.maskPainted) {
      state.maskPainted = true;
      syncMaskUi();
    }
  };
  // The brush outline follows the pointer at the painted size (the brush is in screen pixels).
  const editor = $("mask-editor");
  const cursor = $("brush-cursor");
  const moveCursor = (e) => {
    const r = editor.getBoundingClientRect();
    cursor.style.left = `${e.clientX - r.left}px`;
    cursor.style.top = `${e.clientY - r.top}px`;
    cursor.hidden = e.pointerType === "touch";
  };
  canvas.addEventListener("pointerenter", moveCursor);
  canvas.addEventListener("pointerleave", () => { cursor.hidden = true; });
  canvas.addEventListener("pointermove", moveCursor);
  const syncCursor = () => {
    const size = Number($("mask-brush").value);
    cursor.style.width = cursor.style.height = `${size}px`;
    cursor.classList.toggle("erase", $("mask-erase").checked);
  };
  $("mask-brush").addEventListener("input", syncCursor);
  $("mask-erase").addEventListener("change", syncCursor);
  syncCursor();
  initMaskDialog(syncCursor);
  canvas.addEventListener("pointerdown", (e) => {
    if (e.button !== 0) return;
    e.preventDefault();
    try { canvas.setPointerCapture(e.pointerId); } catch { /* synthetic pointers */ }
    last = point(e);
    stroke(null, last);
  });
  canvas.addEventListener("pointermove", (e) => {
    if (!last) return;
    const p = point(e);
    stroke(last, p);
    last = p;
  });
  const end = () => { last = null; };
  canvas.addEventListener("pointerup", end);
  canvas.addEventListener("pointercancel", end);
  $("mask-clear").addEventListener("click", clearMask);
  $("inpaint-method").addEventListener("change", syncMaskUi);
  $("mask-blur").addEventListener("input", () => {
    $("mask-blur-out").value = $("mask-blur").value;
  });
}

/// Full-screen mask painting: the editor and its tools move into a modal, sized to fit the
/// window, and back when it closes (the same canvas: nothing to copy).
function initMaskDialog(syncCursor) {
  const dialog = $("mask-dialog");
  const editor = $("mask-editor");
  const tools = $("mask-tools");
  const img = $("init-img");
  const home = { editor: editor.parentNode, before: editor.nextSibling };
  const toolsHome = { parent: tools.parentNode, before: tools.nextSibling };
  const fit = () => {
    if (!dialog.open || !img.naturalWidth) return;
    const stage = $("mask-dialog-stage");
    const pad = 24;
    const scale = Math.min(
      (stage.clientWidth - pad) / img.naturalWidth,
      (stage.clientHeight - pad) / img.naturalHeight,
    );
    img.style.width = `${Math.floor(img.naturalWidth * scale)}px`;
    img.style.height = `${Math.floor(img.naturalHeight * scale)}px`;
  };
  $("mask-fullscreen").addEventListener("click", () => {
    $("mask-dialog-stage").appendChild(editor);
    $("mask-dialog-tools").appendChild(tools);
    dialog.showModal();
    fit();
  });
  dialog.addEventListener("close", () => {
    img.style.width = img.style.height = "";
    home.editor.insertBefore(editor, home.before);
    toolsHome.parent.insertBefore(tools, toolsHome.before);
    $("brush-cursor").hidden = true;
  });
  $("mask-dialog-done").addEventListener("click", () => dialog.close());
  window.addEventListener("resize", fit);
  // [ and ] resize the brush (in the dialog, or anywhere while the init image is shown).
  document.addEventListener("keydown", (e) => {
    if (e.key !== "[" && e.key !== "]") return;
    if (!dialog.open && $("init-preview").hidden) return;
    if (e.target.closest && e.target.closest("input[type=text], input[type=number], textarea")) return;
    const brush = $("mask-brush");
    // About 15% a press, at least one pixel.
    const cur = Number(brush.value);
    const v = e.key === "]"
      ? Math.max(cur + 1, Math.round(cur * 1.15))
      : Math.min(cur - 1, Math.round(cur / 1.15));
    brush.value = Math.min(Number(brush.max), Math.max(Number(brush.min), v));
    syncCursor();
    e.preventDefault();
  });
}

// ---------- init image from the clipboard ----------

/// Reads a blob as a data URL.
function blobToDataUrl(blob) {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => resolve(reader.result);
    reader.onerror = () => reject(reader.error);
    reader.readAsDataURL(blob);
  });
}

/// Whether the init image can be set here (img2img / inpainting is shown).
function initBoxUsable() {
  return !$("init-box").hidden;
}

/// The first image on the clipboard (the async Clipboard API), or `null`.
async function clipboardImage() {
  const items = await navigator.clipboard.read();
  for (const item of items) {
    const type = item.types.find((t) => t.startsWith("image/"));
    if (type) return item.getType(type);
  }
  return null;
}

/// The "Paste image" button: shown when the clipboard holds an image. Reading the clipboard
/// needs a secure context (HTTPS or localhost) and, in Chromium, the clipboard-read
/// permission: once granted the button follows the clipboard (checked when the window gets
/// the focus); before that it is shown and asks on click. Without the API (plain HTTP on the
/// network) only Ctrl+V / ⌘V works.
async function syncPasteButton() {
  const button = $("init-paste");
  if (!navigator.clipboard || !navigator.clipboard.read) {
    button.hidden = true;
    return;
  }
  let granted = false;
  try {
    granted = (await navigator.permissions.query({ name: "clipboard-read" })).state === "granted";
  } catch { /* Firefox and Safari: no such permission; they ask on read */ }
  if (!granted) {
    button.hidden = false;
    return;
  }
  try {
    button.hidden = !(await clipboardImage());
  } catch {
    button.hidden = true;
  }
}

async function pasteFromButton() {
  try {
    const blob = await clipboardImage();
    if (!blob) {
      $("init-paste").hidden = true;
      return showError("The clipboard has no image.");
    }
    useInitBlob(blob);
  } catch (e) {
    showError("Could not read the clipboard: " + (e && e.message ? e.message : e));
  }
}

async function useInitBlob(blob) {
  setInitImage(await blobToDataUrl(blob));
  $("init-box").open = true;
}

function initPaste() {
  $("init-paste").addEventListener("click", pasteFromButton);
  window.addEventListener("focus", syncPasteButton);
  document.addEventListener("visibilitychange", () => {
    if (!document.hidden) syncPasteButton();
  });
  $("init-box").addEventListener("toggle", syncPasteButton);
  syncPasteButton();
  // Ctrl+V / ⌘V anywhere on the page (not into a text field) with an image: the init image.
  document.addEventListener("paste", (e) => {
    if (!initBoxUsable() || $("crop-dialog").open) return;
    const file = [...(e.clipboardData ? e.clipboardData.files : [])].find((f) => f.type.startsWith("image/"));
    if (!file) return;
    const t = e.target;
    const typing = t && t.closest && t.closest("textarea, input:not([type=file]):not([type=checkbox]):not([type=range])");
    // Text fields still take text; an image has nowhere else to go there either.
    if (typing && e.clipboardData.types.includes("text/plain")) return;
    e.preventDefault();
    useInitBlob(file);
  });
}

/// Uses a generated image as the init image (to inpaint or transform it).
async function editImage(item) {
  const blob = await (await fetch(item.url)).blob();
  const dataUrl = await new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => resolve(reader.result);
    reader.onerror = () => reject(reader.error);
    reader.readAsDataURL(blob);
  });
  // The settings of the image, at its generated size (`reuse`), without upscaling again: the
  // kept area then stays the same pixels.
  reuse(item);
  $("upscale").value = "none";
  syncUpscale();
  setInitImage(dataUrl);
  $("init-box").open = true;
  $("init-box").scrollIntoView({ behavior: "smooth", block: "start" });
}

function showError(text) {
  $("error").hidden = !text;
  $("error").textContent = text || "";
}

// ---------- generation ----------

/// Submits the form as a new job. Jobs queue on the server, each with its own event stream;
/// the form stays usable.
function generate(event, form) {
  event.preventDefault();
  showError("");
  const params = readForm();
  if (form) params.model = "workflow";
  if (!form && !params.prompt.trim()) return showError("Enter a prompt.");
  if (params.reference_images && params.reference_images.length === 0) {
    return showError("Add at least one reference image.");
  }
  const run = {
    id: ++state.jobSeq,
    controller: new AbortController(),
    params,
    // Elapsed time is always computed from the job's start timestamp (never accumulated).
    submittedAt: performance.now(),
    startedAt: null,
    phase: "Waiting for the server…",
    stepText: "–",
    sigmaText: "",
    perStep: null,
    stepTimes: [],
    progress: 0,
    etaAt: null,
    images: params.n,
    status: "submitting", // submitting | queued | running | done | failed | cancelled
    ahead: null,
    startAt: null, // estimated start (queued)
    duration: null, // estimated duration, seconds
    error: null,
    finished: false,
    // An imported workflow's multipart form (see `initWorkflows`).
    form: form || null,
  };
  state.runs.push(run);
  renderQueue();
  runJob(run);
}

/// Makes `run` the job the generation card shows (it started on the server).
function showRun(run) {
  state.current = run;
  if (state.timer) clearInterval(state.timer);
  state.timer = setInterval(() => renderClock(run), 500);
  $("current").textContent = "";
  $("preview-box").hidden = true;
  $("preview-img").removeAttribute("src");
  $("idle").hidden = true;
  $("cancel").hidden = false;
  renderProgress(run);
}

async function runJob(run) {
  try {
    // An imported workflow posts its form to /v1/workflows/run; everything else is a preset.
    const resp = run.form
      ? await fetch("/v1/workflows/run", {
          method: "POST",
          headers: headers(false),
          body: run.form,
          signal: run.controller.signal,
        })
      : await fetch("/v1/ui/generate", {
          method: "POST",
          headers: headers(true),
          body: JSON.stringify(run.params),
          signal: run.controller.signal,
        });
    if (!resp.ok) throw new Error(await apiError(resp));
    await readEvents(resp, (ev) => onEvent(run, ev));
    if (!run.finished) throw new Error("The connection to the server was lost.");
  } catch (e) {
    if (e.name === "AbortError" || run.controller.signal.aborted) {
      run.status = "cancelled";
      run.phase = "Cancelled";
    } else {
      run.status = "failed";
      run.phase = "Failed";
      run.error = e.message || String(e);
      addFailure(run.params, run.error, run.startedAt ? elapsedSeconds(run) : 0);
      if (state.current !== run) showError(run.error);
    }
  } finally {
    run.etaAt = null;
    run.endedAt = performance.now();
    state.runs = state.runs.filter((r) => r !== run);
    renderQueue();
    if (state.current === run) {
      clearInterval(state.timer);
      state.timer = null;
      $("preview-box").hidden = true;
      $("preview-img").removeAttribute("src");
      $("cancel").hidden = true;
      renderProgress(run);
    }
    // Model states may have changed (a download completed).
    loadModels().catch(() => {});
  }
}

/// Parses a server-sent event stream, calling `handle` with each JSON event.
async function readEvents(resp, handle) {
  const reader = resp.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";
  for (;;) {
    const { value, done } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });
    let end;
    while ((end = buffer.indexOf("\n\n")) >= 0) {
      const chunk = buffer.slice(0, end);
      buffer = buffer.slice(end + 2);
      for (const line of chunk.split("\n")) {
        if (line.startsWith("data: ")) handle(JSON.parse(line.slice(6)));
      }
    }
  }
}

function onEvent(run, ev) {
  const now = performance.now();
  if (ev.type === "queued") {
    run.status = "queued";
    run.ahead = ev.ahead;
    if (typeof ev.start_in_s === "number") run.startAt = now + ev.start_in_s * 1000;
    if (typeof ev.duration_s === "number") run.duration = ev.duration_s;
    renderQueue();
    return;
  }
  if (ev.type === "started") {
    run.status = "running";
    run.startedAt = now;
    run.phase = "Starting…";
    showRun(run);
    renderQueue();
    return;
  }
  // Streams are independent: the next job's "started" can arrive before this one's last
  // events. Those still update the job (and history) but not the card, which shows the new job.
  const shown = state.current === run;
  // The server's whole-job progress and ETA (loads, steps, decoding, image encoding).
  if (typeof ev.progress === "number") run.progress = ev.progress;
  if (typeof ev.eta_s === "number") {
    run.etaS = ev.eta_s;
    run.etaAt = now + ev.eta_s * 1000;
  }
  switch (ev.type) {
    case "phase":
      run.phase = capitalize(ev.phase);
      if (ev.download) {
        const d = ev.download;
        const gb = (b) => (b / 1e9).toFixed(2);
        const parts = [`${gb(d.downloaded)}${d.total ? " / " + gb(d.total) : ""} GB`];
        if (d.percent != null) parts.push(`${d.percent}%`);
        if (d.speed_bps) parts.push(`${(d.speed_bps / 1e6).toFixed(1)} MB/s`);
        if (d.eta_s != null) parts.push(`${formatSeconds(d.eta_s)} left`);
        run.sigmaText = parts.join(" · ");
      }
      if (ev.phase.startsWith("decoding") || ev.phase.startsWith("finishing")) run.sigmaText = "";
      break;
    case "step": {
      if (ev.step_time != null && ev.step_time > 0) run.stepTimes.push(ev.step_time);
      run.phase = ev.images > 1 ? `Sampling · image ${ev.image + 1} of ${ev.images}` : "Sampling";
      run.stepText = `${ev.step} / ${ev.steps}`;
      run.sigmaText = `σ ${ev.sigma.toFixed(3)}`;
      const avg = average(run.stepTimes);
      run.perStep = avg || null;
      break;
    }
    case "preview":
      if (!shown) break;
      // Held only as a data URL in memory, replaced by the next one.
      $("preview-img").src = "data:image/jpeg;base64," + ev.jpeg;
      $("preview-label").textContent = `Preview · step ${ev.step}` +
        (run.images > 1 ? ` · image ${ev.image + 1} of ${run.images}` : "");
      $("preview-box").hidden = false;
      break;
    case "image": {
      const item = addImage(run.params, ev, elapsedSeconds(run));
      if (!shown) break;
      // The final image replaces the preview.
      $("preview-box").hidden = true;
      $("preview-img").removeAttribute("src");
      const img = document.createElement("img");
      img.src = item.url;
      img.alt = run.params.prompt;
      img.dataset.id = item.id;
      img.addEventListener("click", () => openViewer(item));
      $("current").appendChild(img);
      break;
    }
    case "done":
      run.finished = true;
      run.status = "done";
      run.progress = 1;
      run.etaAt = null;
      run.sigmaText = "";
      run.phase = `Done in ${formatSeconds(elapsedSeconds(run))}`;
      break;
    case "error":
      run.finished = true;
      throw new Error(ev.error.message);
  }
  renderProgress(run);
  renderQueue();
}

function elapsedSeconds(run) {
  if (!run.startedAt) return 0;
  return ((run.endedAt || performance.now()) - run.startedAt) / 1000;
}

/// Whole seconds; minutes from a minute on.
function formatSeconds(s) {
  const total = Math.max(0, Math.floor(s));
  if (total < 60) return `${total} s`;
  const m = Math.floor(total / 60);
  return `${m} min ${String(total % 60).padStart(2, "0")} s`;
}

/// The ticking parts: elapsed and the ETA countdown.
function renderClock(run) {
  if (state.current !== run) return;
  $("elapsed").textContent = formatSeconds(elapsedSeconds(run));
  $("eta").textContent = run.etaAt && run.status === "running"
    ? formatSeconds(Math.max(0, (run.etaAt - performance.now()) / 1000))
    : "–";
}

/// The whole panel from the job's state.
function renderProgress(run) {
  if (state.current !== run) return;
  const panel = $("progress");
  panel.hidden = false;
  panel.classList.toggle("running", run.status === "running");
  panel.classList.toggle("failed", run.status === "failed" || run.status === "cancelled");
  $("phase").textContent = run.phase;
  $("step-label").textContent = run.sigmaText;
  $("step-count").textContent = run.stepText;
  $("step-time").textContent = run.perStep ? `${run.perStep.toFixed(1)} s` : "–";
  $("bar-fill").style.width = `${(Math.min(1, Math.max(0, run.progress)) * 100).toFixed(1)}%`;
  $("progress-error").hidden = !run.error;
  $("progress-error").textContent = run.error || "";
  renderClock(run);
}

/// The queue panel: the running job and the waiting ones, in server order.
function renderQueue() {
  const list = $("queue");
  list.textContent = "";
  const runs = [...state.runs].sort((a, b) => queueOrder(a) - queueOrder(b) || a.id - b.id);
  $("queue-panel").hidden = runs.length === 0;
  $("queue-count").textContent = runs.length ? `(${runs.length})` : "";
  $("cancel-queued").hidden = !runs.some((r) => r.status === "queued" || r.status === "submitting");
  // While a job runs or waits, a new submission joins the queue.
  $("generate").textContent = runs.length ? "Queue" : "Generate";
  const now = performance.now();
  for (const run of runs) {
    const li = document.createElement("li");
    li.className = "queue-item " + run.status;
    li.dataset.id = run.id;
    const main = document.createElement("div");
    main.className = "queue-main";
    const title = document.createElement("div");
    title.className = "queue-title";
    const p = run.params;
    const refs = p.reference_images ? ` · ${p.reference_images.length} ref${p.reference_images.length > 1 ? "s" : ""}` : "";
    title.textContent = `${p.model} · ${sizeLabel(p)}${p.n > 1 ? ` · ${p.n} images` : ""}${refs}`;
    const prompt = document.createElement("div");
    prompt.className = "queue-prompt";
    prompt.textContent = p.prompt.length > 80 ? p.prompt.slice(0, 80) + "…" : p.prompt;
    const status = document.createElement("div");
    status.className = "queue-status";
    status.textContent = queueStatus(run, now);
    main.append(title, prompt, status);
    const cancel = document.createElement("button");
    cancel.type = "button";
    cancel.className = "queue-cancel";
    cancel.title = "Cancel";
    cancel.setAttribute("aria-label", "Cancel");
    cancel.textContent = "×";
    cancel.addEventListener("click", () => run.controller.abort());
    li.append(main, cancel);
    list.appendChild(li);
  }
}

function queueOrder(run) {
  if (run.status === "running") return -1;
  if (run.status === "queued") return run.ahead ?? 1e6;
  return 1e6;
}

function queueStatus(run, now) {
  if (run.status === "running") {
    const left = run.etaAt ? ` · done in ~${formatSeconds((run.etaAt - now) / 1000)}` : "";
    return `Running · ${Math.round(run.progress * 100)}%${left}`;
  }
  if (run.status === "queued") {
    const pos = run.ahead != null ? `#${run.ahead + 1} in queue` : "Queued";
    const start = run.startAt ? ` · starts in ~${formatSeconds((run.startAt - now) / 1000)}` : "";
    const end = run.startAt && run.duration
      ? ` · done in ~${formatSeconds((run.startAt - now) / 1000 + run.duration)}`
      : "";
    return pos + start + end;
  }
  return "Sending…";
}

function cancelQueued() {
  for (const run of state.runs) {
    if (run.status === "queued" || run.status === "submitting") run.controller.abort();
  }
}

function capitalize(s) {
  return s ? s[0].toUpperCase() + s.slice(1) : s;
}

function average(xs) {
  return xs.length ? xs.reduce((a, b) => a + b, 0) / xs.length : 0;
}

// ---------- history (page memory only) ----------

function addImage(params, ev, seconds) {
  const bytes = Uint8Array.from(atob(ev.png), (c) => c.charCodeAt(0));
  const url = URL.createObjectURL(new Blob([bytes], { type: "image/png" }));
  const item = {
    id: state.nextId++,
    url,
    params,
    seed: ev.seed,
    width: ev.width,
    height: ev.height,
    seconds,
  };
  state.history.unshift(item);
  renderHistory();
  return item;
}

/// A failed job in the history: its settings and the error.
function addFailure(params, error, seconds) {
  state.history.unshift({ id: state.nextId++, failed: error, params, seed: params.seed, seconds });
  renderHistory();
}

function renderHistory() {
  if (state.viewing && !state.history.includes(state.viewing)) closeViewer();
  else if (state.viewing) renderViewerNav();
  const box = $("history");
  box.textContent = "";
  $("empty").hidden = state.history.length > 0;
  $("count").textContent = state.history.length ? `(${state.history.length})` : "";
  $("clear").hidden = state.history.length === 0;
  for (const item of state.history) {
    const card = document.createElement("div");
    card.className = item.failed ? "card failed" : "card";
    let img;
    if (item.failed) {
      img = document.createElement("div");
      img.className = "failed-box";
      img.textContent = "Failed: " + item.failed;
    } else {
      img = document.createElement("img");
      img.src = item.url;
      img.alt = item.params.prompt;
      img.addEventListener("click", () => openViewer(item));
    }
    const meta = document.createElement("div");
    meta.className = "meta";
    const prompt = document.createElement("div");
    prompt.className = "prompt";
    prompt.textContent = item.params.prompt;
    const line = document.createElement("div");
    line.textContent = item.failed
      ? `${item.params.model} · ${sizeLabel(item.params)} · failed after ${formatSeconds(item.seconds)}`
      : `${item.params.model} · ${item.width}×${item.height}${item.params.upscale ? ` (upscaled ${item.params.upscale.replace("x", "×")})` : ""} · seed ${item.seed} · ${formatSeconds(item.seconds)}`;
    meta.append(prompt, line);
    const buttons = document.createElement("div");
    buttons.className = "buttons";
    if (!item.failed) buttons.append(button("Download", () => download(item)));
    buttons.append(button("Reuse settings", () => reuse(item)), button("Remove", () => remove(item)));
    card.append(img, meta, buttons);
    box.appendChild(card);
  }
}

function button(label, onClick) {
  const b = document.createElement("button");
  b.type = "button";
  b.className = "link small";
  b.textContent = label;
  b.addEventListener("click", onClick);
  return b;
}

function download(item) {
  const a = document.createElement("a");
  a.href = item.url;
  a.download = `semantic-image-${item.params.model}-${item.seed}.png`;
  a.click();
}

function remove(item) {
  const shown = $("current").querySelector(`img[data-id="${item.id}"]`);
  if (shown) shown.remove();
  if (item.url) URL.revokeObjectURL(item.url);
  state.history = state.history.filter((h) => h !== item);
  renderHistory();
}

function clearAll() {
  for (const item of state.history) if (item.url) URL.revokeObjectURL(item.url);
  $("current").textContent = "";
  state.history = [];
  renderHistory();
}

// ---------- image viewer ----------

/// The images the viewer steps through: the history in its order (newest first), without
/// failed jobs.
function viewable() {
  return state.history.filter((h) => !h.failed);
}

function openViewer(item) {
  showInViewer(item);
  const dialog = $("viewer");
  if (!dialog.open) dialog.showModal();
  // Focus the dialog itself (not a button in the info) so nothing scrolls on open.
  dialog.focus({ preventScroll: true });
  $("viewer-info").scrollTop = 0;
}

function closeViewer() {
  state.viewing = null;
  if ($("viewer").open) $("viewer").close();
}

/// Moves `delta` images through the history (-1: previous, +1: next).
function stepViewer(delta) {
  const list = viewable();
  const i = list.indexOf(state.viewing);
  const next = list[i + delta];
  if (i >= 0 && next) showInViewer(next);
}

function showInViewer(item) {
  state.viewing = item;
  const p = item.params;
  $("viewer-img").src = item.url;
  $("viewer-img").alt = p.prompt;
  const meta = $("viewer-meta");
  meta.textContent = "";
  const preset = state.models.find((m) => m.id === p.model);
  const model = preset ? `${preset.model_name || preset.model || p.model} · ${preset.mode || p.model}` : p.model;
  const rows = [
    ["Model", model],
    ["Size", `${item.width}×${item.height}`],
    ["Steps", p.steps],
    ["CFG", p.cfg],
    ["Sampler", `${p.sampler} / ${p.scheduler}`],
    ["Seed", item.seed],
    ["Time", formatSeconds(item.seconds)],
  ];
  if (p.lora) {
    const [name, strength] = p.lora.split(":");
    rows.push(["LoRA", `${name} × ${strength ?? 1}`]);
  }
  if (p.reference_images) rows.push(["References", p.reference_images.length]);
  if (p.init_image) {
    rows.push([
      p.mask_image ? "Inpainting" : "Init image",
      [
        p.inpaint === "edit" || p.strength == null ? "inpaint LoRA" : `strength ${Number(p.strength).toFixed(2)}`,
        p.mask_image ? `edge blur ${p.mask_blur ?? 8} px` : null,
        p.inpaint_area === "mask" ? "around the mask" : null,
      ]
        .filter(Boolean)
        .join(", "),
    ]);
  }
  if (p.upscale) {
    const up = (state.config.upscalers || []).find((u) => u.id === p.upscale_model);
    rows.push(["Upscaled", `${p.upscale.replace("x", "×")} from ${p.size.replace("x", "×")}${up ? ` (${up.name})` : ""}`]);
  }
  if (p.cache != null) rows.push(["Step cache", p.cache]);
  if (p.eval_last_step) rows.push(["Last step", "evaluated"]);
  for (const [key, value] of rows) {
    const div = document.createElement("div");
    const dt = document.createElement("dt");
    dt.textContent = key;
    const dd = document.createElement("dd");
    dd.textContent = value == null ? "–" : String(value);
    div.append(dt, dd);
    meta.appendChild(div);
  }
  $("viewer-prompt").textContent = p.prompt;
  $("viewer-copy").textContent = "Copy";
  $("viewer-negative-box").hidden = !p.negative_prompt;
  $("viewer-negative").textContent = p.negative_prompt || "";
  renderViewerNav();
}

function renderViewerNav() {
  const list = viewable();
  const i = list.indexOf(state.viewing);
  $("viewer-prev").disabled = i <= 0;
  $("viewer-next").disabled = i < 0 || i >= list.length - 1;
  $("viewer-pos").textContent = i >= 0 && list.length > 1 ? `${i + 1} of ${list.length}` : "";
}

/// Removes the shown image and shows its neighbour (the next one, else the previous one).
function removeFromViewer() {
  const item = state.viewing;
  if (!item) return;
  const list = viewable();
  const i = list.indexOf(item);
  const neighbour = list[i + 1] || list[i - 1];
  // Switch first, so the history re-render keeps the viewer open.
  if (neighbour) showInViewer(neighbour);
  remove(item);
  if (!neighbour) closeViewer();
}

async function copyText(text) {
  try {
    await navigator.clipboard.writeText(text);
    return true;
  } catch (_) {
    // No clipboard API (plain http on another host): the old way.
    const area = document.createElement("textarea");
    area.value = text;
    area.setAttribute("readonly", "");
    area.style.position = "fixed";
    area.style.opacity = "0";
    $("viewer").appendChild(area);
    area.select();
    let ok = false;
    try { ok = document.execCommand("copy"); } catch (_) { /* unsupported */ }
    area.remove();
    return ok;
  }
}

// ---------- wiring ----------

function init() {
  $("form").addEventListener("submit", generate);
  $("cancel").addEventListener("click", () => {
    if (state.current && state.current.status === "running") state.current.controller.abort();
  });
  $("cancel-queued").addEventListener("click", cancelQueued);
  // Queue times count down.
  setInterval(() => { if (state.runs.length) renderQueue(); }, 1000);
  $("model").addEventListener("change", () => {
    $("mode").value = "";
    renderModeSelect();
    updateModelInfo();
    applyDefaults();
  });
  $("mode").addEventListener("change", () => {
    updateModelInfo();
    applyDefaults();
  });
  $("size").addEventListener("change", () => {
    const v = $("size").value;
    if (v !== "custom") {
      const [w, h] = v.split("x");
      $("width").value = w;
      $("height").value = h;
    }
    syncUpscale();
  });
  $("upscale").addEventListener("change", syncUpscale);
  $("upscale-model").addEventListener("change", syncUpscale);
  for (const id of ["width", "height"]) {
    $(id).addEventListener("input", () => setSize($("width").value, $("height").value));
  }
  $("seed-random").addEventListener("change", () => {
    $("seed").disabled = $("seed-random").checked;
  });
  $("cache-on").addEventListener("change", syncCache);
  $("strength").addEventListener("input", () => {
    $("strength-out").value = Number($("strength").value).toFixed(2);
  });
  $("init-file").addEventListener("change", () => {
    const file = $("init-file").files[0];
    if (!file) return setInitImage(null);
    const reader = new FileReader();
    reader.onload = () => setInitImage(reader.result);
    reader.readAsDataURL(file);
  });
  $("init-clear").addEventListener("click", () => setInitImage(null));
  initMask();
  initPaste();
  $("ref-file").addEventListener("change", () => addRefFiles($("ref-file").files));
  initCrop();
  $("clear").addEventListener("click", clearAll);
  $("viewer-close").addEventListener("click", closeViewer);
  $("viewer").addEventListener("click", (e) => {
    // The backdrop, or the empty area around the image.
    if (e.target === $("viewer") || e.target === $("viewer-stage")) closeViewer();
  });
  $("viewer").addEventListener("close", () => { state.viewing = null; });
  $("viewer-prev").addEventListener("click", () => stepViewer(-1));
  $("viewer-next").addEventListener("click", () => stepViewer(1));
  $("viewer-download").addEventListener("click", () => state.viewing && download(state.viewing));
  $("viewer-reuse").addEventListener("click", () => {
    const item = state.viewing;
    closeViewer();
    if (item) reuse(item);
  });
  $("viewer-edit").addEventListener("click", () => {
    const item = state.viewing;
    closeViewer();
    if (item) editImage(item).catch((e) => showError(`Could not use the image: ${e.message || e}`));
  });
  $("viewer-remove").addEventListener("click", removeFromViewer);
  $("viewer-copy").addEventListener("click", async () => {
    if (!state.viewing) return;
    const ok = await copyText(state.viewing.params.prompt);
    $("viewer-copy").textContent = ok ? "Copied" : "Copy failed";
  });
  document.addEventListener("keydown", (e) => {
    if (!$("viewer").open || e.altKey || e.ctrlKey || e.metaKey) return;
    if (e.key === "ArrowLeft") stepViewer(-1);
    else if (e.key === "ArrowRight") stepViewer(1);
    else if (e.key === "Escape") closeViewer();
    else return;
    e.preventDefault();
  });
  // The key is kept in memory only; models load as soon as it is typed.
  let keyTimer = null;
  const keyChanged = () => {
    state.apiKey = $("api-key").value.trim();
    clearTimeout(keyTimer);
    keyTimer = setTimeout(() => loadModels().catch((e) => showModelInfo(e.message)), 300);
  };
  $("api-key").addEventListener("input", keyChanged);
  $("api-key").addEventListener("change", keyChanged);

  loadConfig()
    .then(loadModels)
    .catch((e) => showError("Cannot reach the server: " + e.message));
  // Presets change state while models download.
  setInterval(() => {
    if (!state.runs.length) loadModels().catch(() => {});
  }, 5000);
}

// ---------- workflows (WORKFLOW_GRAPH_PLAN.md §9) ----------

/// "Import workflow…": validates a ComfyUI workflow (API format JSON, or a PNG ComfyUI saved)
/// with the server, shows its diagnostics and plan outline, and runs it with the form's
/// prompt, seed and count, streaming like any job. "Export as ComfyUI workflow" downloads the
/// selected preset as one. Nothing is stored: the file stays in this page's memory.
function initWorkflows() {
  const bar = document.createElement("div");
  bar.className = "hint workflow-bar";
  const pick = document.createElement("input");
  pick.type = "file";
  pick.accept = ".json,.png,application/json,image/png";
  pick.hidden = true;
  const images = document.createElement("input");
  images.type = "file";
  images.accept = "image/*";
  images.multiple = true;
  images.hidden = true;
  const report = document.createElement("div");
  report.className = "workflow-report";
  let file = null;
  let needs = [];
  bar.append(
    button("Import workflow…", () => pick.click()),
    button("Export as ComfyUI workflow", exportPreset),
    pick,
    images,
    report,
  );
  $("model-info").after(bar);

  const show = (lines, actions) => {
    report.textContent = "";
    for (const l of lines) {
      const p = document.createElement("div");
      p.textContent = l;
      report.appendChild(p);
    }
    for (const a of actions || []) report.appendChild(a);
  };
  pick.addEventListener("change", async () => {
    file = pick.files[0] || null;
    pick.value = "";
    if (!file) return;
    const body = new FormData();
    body.append("workflow", file, file.name);
    show([`Checking ${file.name}…`]);
    try {
      const resp = await fetch("/v1/workflows/validate", { method: "POST", headers: headers(false), body });
      const v = await resp.json();
      if (resp.status === 422) {
        file = null;
        return show((v.errors || []).map((e) => `✗ ${e.text}`));
      }
      if (!resp.ok) throw new Error((v.error && v.error.message) || resp.statusText);
      needs = v.images || [];
      const lines = [`${file.name}: ${v.summary}`];
      for (const w of v.warnings || []) lines.push(`⚠ ${w.text}`);
      for (const m of v.missing_files || []) lines.push(`✗ ${m}`);
      if (needs.length) lines.push(`Images: ${needs.join(", ")} (choose files with these names)`);
      lines.push(`Plan: ${(v.plan_outline || []).filter((p) => !p.startsWith("Step")).join(" → ")}`);
      const actions = [];
      if (needs.length) actions.push(button("Images…", () => images.click()));
      if (v.ok) actions.push(button("Run workflow", run));
      show(lines, actions);
    } catch (e) {
      show([`Cannot check the workflow: ${e.message}`]);
    }
  });
  function run(event) {
    if (!file) return;
    const params = readForm();
    const form = new FormData();
    form.append("workflow", file, file.name);
    if (params.prompt.trim()) form.append("prompt", params.prompt);
    if (params.seed !== undefined) form.append("seed", String(params.seed));
    form.append("n", String(params.n || 1));
    form.append("stream", "true");
    for (const f of images.files) form.append(f.name, f, f.name);
    const missing = needs.filter((n) => ![...images.files].some((f) => f.name === n));
    if (missing.length) return showError(`Choose the workflow's images: ${missing.join(", ")}`);
    generate(event, form);
  }
  async function exportPreset() {
    const id = $("mode").value;
    if (!id) return;
    try {
      const resp = await fetch(`/v1/presets/${encodeURIComponent(id)}/workflow`, { headers: headers(false) });
      if (!resp.ok) throw new Error(await apiError(resp));
      const blob = new Blob([JSON.stringify(await resp.json(), null, 1)], { type: "application/json" });
      const a = document.createElement("a");
      a.href = URL.createObjectURL(blob);
      a.download = `${id}.workflow.json`;
      a.click();
      setTimeout(() => URL.revokeObjectURL(a.href), 1000);
    } catch (e) {
      showError(`Export failed: ${e.message}`);
    }
  }
}

init();
initWorkflows();
