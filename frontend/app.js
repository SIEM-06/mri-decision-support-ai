// NeuraScan frontend. Plain ES module, no build step.
//
// How it is organised:
//   api      - talks to the local server
//   screens  - exactly one of four screens is visible (upload, progress, failed, case)
//   viewer   - wraps NiiVue (the WebGL NIfTI viewer)
//   panel    - fills the right-hand panel from the case's measurements
//
// The address bar holds the open case (#/vaka/<id>), so reloading the page
// brings you back to the same case.

import { Niivue, SLICE_TYPE, SHOW_RENDER, MULTIPLANAR_TYPE } from "./vendor/niivue.js";

const $ = (id) => document.getElementById(id);
const SEQUENCES = ["flair", "t1", "t1ce", "t2"];
const SEQUENCE_LABEL = { flair: "FLAIR", t1: "T1", t1ce: "T1ce", t2: "T2" };

// Mask label values and how they are drawn. Order matters for the composition bar.
const LAYERS = [
  { value: 2, name: "Ödem", rgb: [239, 159, 39] },
  { value: 1, name: "Nekrotik çekirdek", rgb: [55, 138, 221] },
  { value: 4, name: "Kontrast tutan", rgb: [226, 75, 74] },
];

const state = {
  model: null,
  caseId: null,
  current: null,          // the open case as returned by the server
  sequence: "flair",
  view: "multi",
  visible: { 1: true, 2: true, 4: true },
  opacity: 0.55,
  verdict: null,
  files: {},              // sequence -> File chosen in the upload form
  pollTimer: null,
  loadToken: 0,           // guards against a slow volume load finishing after a newer one
};

const number = (value, digits = 1) =>
  value.toLocaleString("tr-TR", { minimumFractionDigits: digits, maximumFractionDigits: digits });

// ---- api -----------------------------------------------------------------
async function api(path, options = {}) {
  let response;
  try {
    response = await fetch(path, options);
  } catch {
    throw new Error("Sunucuya ulaşılamıyor. `python -m backend` çalışıyor mu?");
  }
  if (!response.ok) {
    let detail = `Sunucu hatası (${response.status}).`;
    try {
      const body = await response.json();
      if (typeof body.detail === "string") detail = body.detail;
      else if (Array.isArray(body.detail)) detail = "Dört sekansın dördü de gerekli.";
    } catch { /* keep the generic message */ }
    throw new Error(detail);
  }
  return response.json();
}

// ---- screens -------------------------------------------------------------
function show(screen) {
  for (const name of ["upload", "progress", "failed", "case"]) {
    $(`view-${name}`).hidden = name !== screen;
  }
}

function stopPolling() {
  clearInterval(state.pollTimer);
  state.pollTimer = null;
}

// ---- model status --------------------------------------------------------
async function refreshModel() {
  const model = (state.model = await api("/api/model"));
  const chip = $("model-chip");
  if (!model.available) {
    chip.textContent = "Model yok";
    chip.dataset.tone = "danger";
    chip.title = "models/ klasörüne best_model.pt koy ya da python -m backend.make_demo çalıştır";
  } else if (model.is_demo) {
    chip.textContent = "Demo model · sahte veri";
    chip.dataset.tone = "danger";
    chip.title = "Bu model gerçek hasta verisiyle eğitilmedi";
  } else if (model.test_dice) {
    const d = model.test_dice;
    chip.textContent = `Test Dice  WT ${number(d.WT, 2)} · TC ${number(d.TC, 2)} · ET ${number(d.ET, 2)}`;
    chip.dataset.tone = "ok";
    chip.title = `${model.test_cases ?? "?"} ayrılmış test hastasında ortalama`;
  } else {
    chip.textContent = "Model test edilmedi";
    chip.dataset.tone = "warn";
    chip.title = "test_summary.json dosyasını modelin yanına koyunca burada görünür";
  }
  $("demo-button").hidden = !(model.available && model.demo_case_available);
  return model;
}

function modelLine(model) {
  if (!model) return "";
  const parts = ["3D SegResNet", model.name];
  if (model.epoch) parts.push(`epoch ${model.epoch}`);
  let line = parts.filter(Boolean).join(" · ") + ". ";
  if (model.is_demo) return line + "Sahte veriyle eğitilmiş demo modeldir.";
  if (model.test_dice) {
    const d = model.test_dice;
    return line + `${model.test_cases ?? "?"} ayrılmış test hastasında ortalama Dice: ` +
      `tüm tümör ${number(d.WT, 2)}, çekirdek ${number(d.TC, 2)}, kontrast tutan ${number(d.ET, 2)}.`;
  }
  return line + "Bu modelin test başarısı henüz ölçülmedi.";
}

// ---- case list -----------------------------------------------------------
async function refreshCaseList() {
  const cases = await api("/api/cases");
  const select = $("case-select");
  select.replaceChildren();
  const placeholder = new Option(cases.length ? "Vaka seç" : "Kayıtlı vaka yok", "");
  select.add(placeholder);
  const statusText = { done: "", running: " · çalışıyor", queued: " · sırada", failed: " · başarısız" };
  for (const item of cases) {
    const when = new Date(item.created_at).toLocaleString("tr-TR", { day: "2-digit", month: "2-digit", hour: "2-digit", minute: "2-digit" });
    select.add(new Option(`${item.name} · ${when}${statusText[item.status] ?? ""}`, item.id));
  }
  select.value = state.caseId ?? "";
}

// ---- upload form ---------------------------------------------------------
function renderSlots() {
  const list = $("slots");
  list.replaceChildren();
  for (const sequence of SEQUENCES) {
    const file = state.files[sequence];
    const item = document.createElement("li");
    item.className = file ? "is-filled" : "";
    const name = Object.assign(document.createElement("span"), { className: "slot-name", textContent: SEQUENCE_LABEL[sequence] });
    const fileName = Object.assign(document.createElement("span"), { className: "slot-file", textContent: file ? file.name : "dosya seçilmedi" });
    const pick = Object.assign(document.createElement("button"), { className: "slot-pick", type: "button", textContent: file ? "Değiştir" : "Seç" });
    const input = Object.assign(document.createElement("input"), { type: "file", accept: ".nii,.gz", hidden: true });
    input.addEventListener("change", () => {
      if (input.files[0]) { state.files[sequence] = input.files[0]; renderSlots(); }
    });
    pick.addEventListener("click", () => input.click());
    item.append(name, fileName, pick, input);
    list.append(item);
  }
}

// Which sequence a file is, from its name: "..._t1ce.nii.gz" -> "t1ce".
function sequenceFromName(fileName) {
  const lower = fileName.toLowerCase();
  if (/t1ce|t1c|t1gd|t1_gd|t1-ce/.test(lower)) return "t1ce";
  if (/flair/.test(lower)) return "flair";
  if (/t2/.test(lower)) return "t2";
  if (/t1/.test(lower)) return "t1";
  return null;
}

function assignFiles(fileList) {
  const unmatched = [];
  for (const file of fileList) {
    // An expert mask (..._seg.nii) is not an input; BraTS folders contain one, so skip it quietly.
    if (/seg/i.test(file.name)) continue;
    const sequence = sequenceFromName(file.name);
    if (sequence) state.files[sequence] = file;
    else unmatched.push(file.name);
  }
  renderSlots();
  showUploadError(unmatched.length
    ? `Şu dosyaların hangi sekans olduğu adından anlaşılmadı: ${unmatched.join(", ")}. Aşağıdan elle seç.`
    : "");
}

function showUploadError(message) {
  $("upload-error").textContent = message;
  $("upload-error").hidden = !message;
}

function openUpload() {
  stopPolling();
  state.caseId = null;
  state.current = null;
  state.files = {};
  $("case-name").value = "";
  showUploadError(state.model && !state.model.available
    ? "Model dosyası yok. Eğittiğin best_model.pt dosyasını models/ klasörüne koy ya da `python -m backend.make_demo` ile demo model üret, sonra sayfayı yenile."
    : "");
  renderSlots();
  $("case-select").value = "";
  if (location.hash) history.replaceState(null, "", location.pathname);
  show("upload");
}

async function submitUpload(event) {
  event.preventDefault();
  const missing = SEQUENCES.filter((s) => !state.files[s]).map((s) => SEQUENCE_LABEL[s]);
  if (missing.length) return showUploadError(`Eksik sekans: ${missing.join(", ")}.`);

  const body = new FormData();
  for (const sequence of SEQUENCES) body.append(sequence, state.files[sequence]);
  body.append("name", $("case-name").value);
  await startCase(() => api("/api/cases", { method: "POST", body }), event.submitter);
}

async function startCase(request, button) {
  showUploadError("");
  button?.setAttribute("aria-busy", "true");
  try {
    const created = await request();
    location.hash = `#/vaka/${created.id}`;      // triggers openCase through the hashchange handler
  } catch (error) {
    showUploadError(error.message);
  } finally {
    button?.removeAttribute("aria-busy");
  }
}

// ---- opening a case ------------------------------------------------------
async function openCase(caseId) {
  stopPolling();
  state.caseId = caseId;
  let current;
  try {
    current = await api(`/api/cases/${caseId}`);
  } catch (error) {
    openUpload();
    return showUploadError(error.message);
  }
  if (state.caseId !== caseId) return;            // the user moved on while we waited
  state.current = current;
  refreshCaseList();

  if (current.status === "done") return showCase(current);
  if (current.status === "failed") {
    $("failed-message").textContent = current.error || "Bilinmeyen hata.";
    return show("failed");
  }

  // queued or running: show progress and poll until it settles.
  $("progress-name").textContent = current.name;
  const started = new Date(current.created_at).getTime();
  const tick = () => {
    const seconds = Math.max(0, Math.round((Date.now() - started) / 1000));
    $("progress-time").textContent = seconds < 60 ? `${seconds} sn` : `${Math.floor(seconds / 60)} dk ${seconds % 60} sn`;
  };
  tick();
  show("progress");
  state.pollTimer = setInterval(async () => {
    tick();
    try {
      const latest = await api(`/api/cases/${caseId}`);
      if (latest.status === "done" || latest.status === "failed") openCase(caseId);
    } catch { /* server briefly busy: keep waiting */ }
  }, 1000);
}

async function showCase(current) {
  show("case");
  renderPanel(current);
  state.sequence = "flair";
  state.view = "multi";
  state.visible = { 1: true, 2: true, 4: true };
  for (const box of document.querySelectorAll("#layers input")) box.checked = true;
  syncControls();
  await viewer.load(current.id, state.sequence, { jumpTo: current.analysis.key_mm });
}

// ---- right-hand panel ----------------------------------------------------
function renderPanel(current) {
  const analysis = current.analysis;
  const volumes = analysis.volumes_cm3;
  $("demo-banner").hidden = !current.model?.is_demo;
  $("summary").textContent = current.summary;
  $("vol-wt").textContent = number(volumes.WT);
  $("vol-tc").textContent = number(volumes.TC);
  $("vol-et").textContent = number(volumes.ET);

  // Composition of the whole tumour: edema = WT - TC, necrotic core = TC - ET, enhancing = ET.
  const parts = [
    { layer: LAYERS[0], value: volumes.WT - volumes.TC },
    { layer: LAYERS[1], value: volumes.TC - volumes.ET },
    { layer: LAYERS[2], value: volumes.ET },
  ];
  const bar = $("composition");
  bar.replaceChildren();
  const described = [];
  for (const part of parts) {
    const share = volumes.WT > 0 ? Math.max(0, part.value) / volumes.WT : 0;
    const segment = document.createElement("span");
    segment.style.width = `${share * 100}%`;
    segment.style.background = `rgb(${part.layer.rgb.join(",")})`;
    segment.title = `${part.layer.name}: %${number(share * 100, 0)}`;
    bar.append(segment);
    described.push(`${part.layer.name} %${number(share * 100, 0)}`);
  }
  bar.setAttribute("aria-label", `Tümör bileşimi: ${described.join(", ")}`);

  if (analysis.has_tumor) {
    const d = analysis.diameters_mm;
    $("fact-diameter").textContent = `${number(d.long, 0)} × ${number(d.short, 0)} mm · kesit ${d.slice_index + 1}/${d.num_slices}`;
    $("fact-side").textContent = analysis.side === "left" ? "Sol" : "Sağ";
    $("fact-midline").textContent = analysis.crosses_midline ? "Geçiyor" : "Geçmiyor";
  } else {
    for (const id of ["fact-diameter", "fact-side", "fact-midline"]) $(id).textContent = "–";
  }
  $("jump-button").hidden = !analysis.has_tumor;
  $("model-line").textContent = modelLine(current.model);

  state.verdict = current.review?.verdict ?? null;
  $("review-note").value = current.review?.note ?? "";
  $("review-status").textContent = current.review ? `Kaydedildi · ${timeOf(current.review.saved_at)}` : "";
}

const timeOf = (iso) => new Date(iso).toLocaleTimeString("tr-TR", { hour: "2-digit", minute: "2-digit" });

function syncControls() {
  for (const button of document.querySelectorAll("#sequence-control button"))
    button.setAttribute("aria-pressed", String(button.dataset.sequence === state.sequence));
  for (const button of document.querySelectorAll("#view-control button"))
    button.setAttribute("aria-pressed", String(button.dataset.view === state.view));
  for (const button of document.querySelectorAll("#verdict-control button"))
    button.setAttribute("aria-pressed", String(button.dataset.verdict === state.verdict));
  $("opacity").value = Math.round(state.opacity * 100);
  $("opacity-value").textContent = `${Math.round(state.opacity * 100)}%`;
}

async function saveReview() {
  if (!state.verdict) {
    $("review-status").textContent = "Önce Uygun, Kısmen ya da Hatalı seç.";
    return false;
  }
  try {
    const saved = await api(`/api/cases/${state.caseId}/review`, {
      method: "PUT",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ verdict: state.verdict, note: $("review-note").value }),
    });
    state.current = saved;
    $("review-status").textContent = `Kaydedildi · ${timeOf(saved.review.saved_at)}`;
    return true;
  } catch (error) {
    $("review-status").textContent = error.message;
    return false;
  }
}

function reviewIsDirty() {
  const saved = state.current?.review;
  const note = $("review-note").value.trim();
  if (!saved) return Boolean(state.verdict);
  return saved.verdict !== state.verdict || saved.note !== note;
}

// ---- viewer (NiiVue) -----------------------------------------------------
const viewer = {
  nv: null,
  ready: null,

  message(text) {
    $("viewer-message").textContent = text;
    $("viewer-message").hidden = !text;
  },

  init() {
    if (this.ready) return this.ready;
    const probe = document.createElement("canvas").getContext("webgl2");
    if (!probe) {
      this.message("Bu tarayıcıda WebGL2 kapalı; görüntüler gösterilemiyor. Ölçümler sağdaki panelde.");
      return (this.ready = Promise.reject(new Error("WebGL2 yok")));
    }
    this.nv = new Niivue({
      backColor: [0, 0, 0, 1],
      crosshairColor: [0.93, 0.94, 0.94, 0.6],
      crosshairWidthUnit: "percent",
      crosshairWidth: 0.3,
      crosshairGap: 8,
      isRadiologicalConvention: true,     // patient's right on the left of the picture
      isColorbar: false,
      isOrientCube: false,
      multiplanarLayout: MULTIPLANAR_TYPE.GRID,
      multiplanarShowRender: SHOW_RENDER.NEVER,
      show3Dcrosshair: false,
    });
    this.nv.onLocationChange = (location) => this.readout(location);
    return (this.ready = this.nv.attachToCanvas($("gl")));
  },

  // Load one sequence plus the mask. `jumpTo` (mm) moves the crosshair after loading;
  // without it the current position is kept, so switching sequence stays on the same slice.
  async load(caseId, sequence, { jumpTo = null } = {}) {
    const token = ++state.loadToken;
    try { await this.init(); } catch { return; }
    this.message(`${SEQUENCE_LABEL[sequence]} yükleniyor`);
    const keep = jumpTo ? null : Array.from(this.nv.scene.crosshairPos);
    try {
      await this.nv.loadVolumes([
        { url: `/api/cases/${caseId}/volumes/${sequence}.nii.gz` },
        { url: `/api/cases/${caseId}/volumes/seg.nii.gz`, opacity: state.opacity },
      ]);
    } catch (error) {
      if (token === state.loadToken) this.message(`Görüntü yüklenemedi: ${error.message ?? error}`);
      return;
    }
    if (token !== state.loadToken) return;        // a newer load superseded this one
    this.applyLayers();
    this.setView(state.view);
    if (jumpTo) this.jump(jumpTo);
    else { this.nv.scene.crosshairPos = keep; this.nv.drawScene(); }
    this.message("");
  },

  // Colours per label value. A hidden layer gets alpha 0.
  applyLayers() {
    const mask = this.nv?.volumes[1];
    if (!mask) return;
    const table = { R: [0, 0, 0, 0, 0], G: [0, 0, 0, 0, 0], B: [0, 0, 0, 0, 0], A: [0, 0, 0, 0, 0], I: [0, 1, 2, 3, 4], labels: ["", "", "", "", ""] };
    for (const layer of LAYERS) {
      [table.R[layer.value], table.G[layer.value], table.B[layer.value]] = layer.rgb;
      table.A[layer.value] = state.visible[layer.value] ? 255 : 0;
      table.labels[layer.value] = layer.name;
    }
    mask.setColormapLabel(table);
    this.nv.updateGLVolume();
  },

  setOpacity(value) {
    if (this.nv?.volumes[1]) this.nv.setOpacity(1, value);
  },

  setView(view) {
    if (!this.nv) return;
    const types = { multi: SLICE_TYPE.MULTIPLANAR, axial: SLICE_TYPE.AXIAL, coronal: SLICE_TYPE.CORONAL, sagittal: SLICE_TYPE.SAGITTAL };
    if (view === "multi") {
      // Big axial view on the left, coronal and sagittal stacked on the right.
      this.nv.setCustomLayout([
        { sliceType: SLICE_TYPE.AXIAL, position: [0, 0, 0.62, 1] },
        { sliceType: SLICE_TYPE.CORONAL, position: [0.62, 0, 0.38, 0.5] },
        { sliceType: SLICE_TYPE.SAGITTAL, position: [0.62, 0.5, 0.38, 0.5] },
      ]);
    } else {
      this.nv.clearCustomLayout();
    }
    this.nv.setSliceType(types[view]);
  },

  jump(mm) {
    if (!this.nv?.volumes.length) return;
    this.nv.scene.crosshairPos = this.nv.mm2frac(mm);
    this.nv.drawScene();
    this.nv.createOnLocationChange();             // refresh the readout for the new position
  },

  readout(location) {
    const base = this.nv.volumes[0];
    if (!base || !location) return;
    const slices = base.dimsRAS[3];
    const slice = Math.min(slices, Math.max(1, Math.round(location.frac[2] * (slices - 1)) + 1));
    $("readout-slice").textContent = `Aksiyel ${slice}/${slices}`;
    $("readout-mm").textContent = `${number(location.mm[0], 0)}, ${number(location.mm[1], 0)}, ${number(location.mm[2], 0)} mm`;
    const value = Math.round(location.values?.[1]?.value ?? 0);
    const layer = LAYERS.find((l) => l.value === value);
    const label = $("readout-label");
    label.textContent = layer ? layer.name : "";
    label.style.setProperty("--c", layer && state.visible[value] ? `rgb(${layer.rgb.join(",")})` : "transparent");
  },
};

// ---- wiring --------------------------------------------------------------
function route() {
  const match = location.hash.match(/^#\/vaka\/([a-z0-9-]+)$/);
  if (match) openCase(match[1]);
  else openUpload();
}

function wire() {
  $("upload-form").addEventListener("submit", submitUpload);
  $("demo-button").addEventListener("click", (e) => startCase(() => api("/api/cases/demo", { method: "POST" }), e.currentTarget));

  const dropzone = $("dropzone");
  const multi = $("multi-input");
  dropzone.addEventListener("click", () => multi.click());
  dropzone.addEventListener("keydown", (e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); multi.click(); } });
  multi.addEventListener("change", () => { assignFiles(multi.files); multi.value = ""; });
  for (const type of ["dragenter", "dragover"])
    dropzone.addEventListener(type, (e) => { e.preventDefault(); dropzone.classList.add("is-over"); });
  for (const type of ["dragleave", "drop"])
    dropzone.addEventListener(type, (e) => { e.preventDefault(); dropzone.classList.remove("is-over"); });
  dropzone.addEventListener("drop", (e) => assignFiles(e.dataTransfer.files));
  // Dropping a file outside the zone must not make the browser navigate away to it.
  for (const type of ["dragover", "drop"]) window.addEventListener(type, (e) => e.preventDefault());

  $("new-case").addEventListener("click", openUpload);
  document.querySelector('[data-action="new-case"]').addEventListener("click", openUpload);
  $("case-select").addEventListener("change", (e) => {
    if (e.target.value) location.hash = `#/vaka/${e.target.value}`;
  });

  $("sequence-control").addEventListener("click", (e) => {
    const sequence = e.target.dataset.sequence;
    if (!sequence || sequence === state.sequence) return;
    state.sequence = sequence;
    syncControls();
    viewer.load(state.caseId, sequence);
  });
  $("view-control").addEventListener("click", (e) => {
    if (!e.target.dataset.view) return;
    state.view = e.target.dataset.view;
    syncControls();
    viewer.setView(state.view);
  });
  $("jump-button").addEventListener("click", () => viewer.jump(state.current.analysis.key_mm));

  $("layers").addEventListener("change", (e) => {
    state.visible[Number(e.target.dataset.label)] = e.target.checked;
    viewer.applyLayers();
  });
  $("opacity").addEventListener("input", (e) => {
    state.opacity = Number(e.target.value) / 100;
    $("opacity-value").textContent = `${e.target.value}%`;
    viewer.setOpacity(state.opacity);
  });

  $("verdict-control").addEventListener("click", (e) => {
    if (!e.target.dataset.verdict) return;
    state.verdict = e.target.dataset.verdict;
    syncControls();
    $("review-status").textContent = "Kaydedilmedi";
  });
  $("review-note").addEventListener("input", () => { $("review-status").textContent = "Kaydedilmedi"; });
  $("save-review").addEventListener("click", saveReview);
  $("report-button").addEventListener("click", async () => {
    // Open the tab first (inside the click) so pop-up blockers allow it, then point it at the PDF.
    const tab = window.open("", "_blank");
    if (reviewIsDirty()) await saveReview();
    const url = `/api/cases/${state.caseId}/report.pdf?t=${Date.now()}`;
    if (tab) tab.location = url; else location.href = url;
  });

  window.addEventListener("hashchange", route);
}

async function start() {
  wire();
  renderSlots();
  try {
    await refreshModel();
    await refreshCaseList();
  } catch (error) {
    show("upload");
    return showUploadError(error.message);
  }
  route();
}

// Handy when debugging from the browser console.
window.neurascan = { state, viewer };

start();
