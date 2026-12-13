// NeuraScan frontend. Plain ES module, no build step.
//
// How it is organised:
//   api      - talks to the local server
//   screens  - exactly one of four screens is visible (upload, progress, failed, case)
//   viewer   - wraps NiiVue (the WebGL NIfTI viewer)
//   panel    - fills the right-hand panel from the case's measurements
//   compare  - follow-up comparison with another case (measurements only)
//   keys     - keyboard shortcuts ("?" shows the list)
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
  maskOff: false,         // "M": hide the whole mask without touching the per-layer boxes
  cases: [],              // last case list from the server (for the selector and comparison)
  compare: null,          // the comparison on screen, as returned by /api/compare
  files: {},              // sequence -> File chosen in the upload form
  pollTimer: null,
  loadToken: 0,           // guards against a slow volume load finishing after a newer one
};

const number = (value, digits = 1) =>
  value.toLocaleString("tr-TR", { minimumFractionDigits: digits, maximumFractionDigits: digits });

// "2026-02-21" -> "21.02.2026". Split by hand: new Date("2026-02-21") is UTC midnight
// and can show the previous day in some time zones.
const dateTr = (iso) => (iso ? iso.split("-").reverse().join(".") : "");

// +1,2 / −1,2 with a real minus sign, like the PDF.
function signed(value, digits = 1) {
  const text = number(Math.abs(value), digits);
  if (Number(Math.abs(value).toFixed(digits)) === 0) return text;
  return (value > 0 ? "+" : "−") + text;
}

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
  return response.status === 204 ? null : response.json();   // 204: deleted, no body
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
// Mean HD95 on the test patients, e.g. "WT 4,3 · TC 6,5 · ET yok", or "" when the summary has
// none (older summaries, or HD95 undefined in every case). Same rule as backend/report.py hd95_line.
function hd95Parts(model) {
  const h = model?.test_hd95;
  if (!h || ["WT", "TC", "ET"].every((r) => h[r] == null)) return "";
  return ["WT", "TC", "ET"].map((r) => `${r} ${h[r] == null ? "yok" : number(h[r], 1)}`).join(" · ");
}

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
    const hd95 = hd95Parts(model);
    chip.title = `${model.test_cases ?? "?"} ayrılmış test hastasında ortalama` +
      (hd95 ? `\nHD95 (mm): ${hd95}` : "");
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
    const hd95 = hd95Parts(model);
    return line + `${model.test_cases ?? "?"} ayrılmış test hastasında ortalama Dice: ` +
      `tüm tümör ${number(d.WT, 2)}, çekirdek ${number(d.TC, 2)}, kontrast tutan ${number(d.ET, 2)}.` +
      (hd95 ? ` Ortalama HD95 (mm): ${hd95}.` : "");
  }
  return line + "Bu modelin test başarısı henüz ölçülmedi.";
}

// ---- case list -----------------------------------------------------------
// "Hasta 7 · 21.02.2026 · Kontrol". Without a study date, the upload time stands in.
function caseLabel(item) {
  const when = item.study_date
    ? dateTr(item.study_date)
    : new Date(item.created_at).toLocaleString("tr-TR", { day: "2-digit", month: "2-digit", hour: "2-digit", minute: "2-digit" });
  return [item.patient, when, item.name].filter(Boolean).join(" · ");
}

async function refreshCaseList() {
  const cases = (state.cases = await api("/api/cases"));
  const select = $("case-select");
  select.replaceChildren();
  const placeholder = new Option(cases.length ? "Vaka seç" : "Kayıtlı vaka yok", "");
  select.add(placeholder);
  const statusText = { done: "", running: " · çalışıyor", queued: " · sırada", failed: " · başarısız" };
  for (const item of cases) {
    select.add(new Option(`${caseLabel(item)}${statusText[item.status] ?? ""}`, item.id));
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
  for (const id of ["case-name", "upload-patient", "upload-date"]) $(id).value = "";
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
  body.append("patient", $("upload-patient").value);
  body.append("study_date", $("upload-date").value);     // "" or YYYY-MM-DD from <input type="date">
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
  await refreshCaseList().catch(() => {});        // the list feeds the comparison picker
  if (state.caseId !== caseId) return;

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
  state.maskOff = false;
  for (const box of document.querySelectorAll("#layers input")) box.checked = true;
  closeCompare();
  $("compare-select").replaceChildren();          // a new case starts with the default pick
  fillCompareOptions();
  syncControls();
  await viewer.load(current.id, state.sequence, { jumpTo: current.analysis.key_mm });
}

// ---- right-hand panel ----------------------------------------------------
function renderPanel(current) {
  const analysis = current.analysis;
  const volumes = analysis.volumes_cm3;
  $("demo-banner").hidden = !current.model?.is_demo;
  renderWarnings(current.warnings ?? []);
  renderMeta(current);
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

// Input quality warnings from the upload (backend/quality.py). Amber, plain text.
function renderWarnings(warnings) {
  const list = $("warning-list");
  list.replaceChildren();
  for (const warning of warnings) {
    const item = document.createElement("li");
    item.dataset.level = warning.level;
    item.textContent = (warning.level === "strong" ? "Önemli: " : "") + warning.message;
    list.append(item);
  }
  $("warnings").hidden = warnings.length === 0;
}

// ---- study info (patient label, study date) --------------------------------
function renderMeta(current) {
  $("case-patient").value = current.patient ?? "";
  $("case-date").value = current.study_date ?? "";
  $("meta-status").textContent = "";
}

async function saveMeta() {
  try {
    const saved = await api(`/api/cases/${state.caseId}`, {
      method: "PATCH",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ patient: $("case-patient").value, study_date: $("case-date").value }),
    });
    state.current = saved;
    $("meta-status").textContent = "Kaydedildi";
    await refreshCaseList();
    fillCompareOptions();
    if (state.compare) runCompare();              // the dates decide order and interval
  } catch (error) {
    $("meta-status").textContent = error.message;
  }
}

// ---- follow-up comparison ----------------------------------------------------
// Which case is the earlier one. Same rule as backend/compare.py order_pair, so the
// screen and the PDF agree: both dates known -> dates decide; else the other case is earlier.
function orderPair(current, other) {
  if (current.study_date && other.study_date && current.study_date < other.study_date) return [current, other];
  return [other, current];
}

// Finished cases other than the open one: same patient first, newest study first.
function compareCandidates(current) {
  const byDate = (a, b) =>
    (b.study_date ?? "").localeCompare(a.study_date ?? "") || b.created_at.localeCompare(a.created_at);
  const others = state.cases.filter((c) => c.id !== current.id && c.status === "done").sort(byDate);
  const samePatient = current.patient ? others.filter((c) => c.patient === current.patient) : [];
  return { samePatient, rest: others.filter((c) => !samePatient.includes(c)) };
}

function fillCompareOptions() {
  const current = state.current;
  const select = $("compare-select");
  const previous = select.value;                  // keep the user's pick when the list is rebuilt
  select.replaceChildren();
  const { samePatient, rest } = compareCandidates(current);
  const groups = [[`Aynı hasta (${current.patient})`, samePatient], ["Diğer vakalar", rest]];
  for (const [title, items] of groups) {
    if (!items.length) continue;
    const group = Object.assign(document.createElement("optgroup"), { label: title });
    for (const item of items) group.append(new Option(caseLabel(item), item.id));
    select.append(group);
  }
  // Preselect the most recent same-patient study that is older than this one, if any.
  const earlier = samePatient.find((c) => c.study_date && current.study_date && c.study_date < current.study_date);
  const first = earlier ?? samePatient[0] ?? rest[0];
  const keep = [...samePatient, ...rest].some((c) => c.id === previous);
  if (first) select.value = keep ? previous : first.id;
  const empty = !first;
  select.disabled = $("compare-button").disabled = empty;
  $("compare-status").textContent = empty ? "Karşılaştırılacak başka tamamlanmış vaka yok." : "";
}

async function runCompare() {
  const otherId = $("compare-select").value;
  const other = state.cases.find((c) => c.id === otherId);
  if (!other) return;
  const caseId = state.caseId;
  const [earlier, later] = orderPair(state.current, other);
  $("compare-status").textContent = "Karşılaştırılıyor";
  try {
    const result = await api(`/api/compare?a=${encodeURIComponent(earlier.id)}&b=${encodeURIComponent(later.id)}`);
    if (state.caseId !== caseId) return;            // the user opened another case meanwhile
    state.compare = result;
    renderCompare(result);
    $("compare-status").textContent = "";
  } catch (error) {
    closeCompare();
    $("compare-status").textContent = error.message;
  }
}

function renderCompare(result) {
  const { earlier, later, days } = result;
  const side = (c) => `${c.name} (${c.study_date ? dateTr(c.study_date) : "tarih yok"})`;
  $("compare-heading").textContent =
    `Önceki: ${side(earlier)} → Sonraki: ${side(later)}` + (days !== null ? ` · ${days} gün` : "");

  const names = { WT: "Tüm tümör", TC: "Çekirdek", ET: "Kontrast tutan" };
  const rows = $("compare-rows");
  rows.replaceChildren();
  const addRow = (cells) => {
    const tr = document.createElement("tr");
    for (const text of cells) tr.append(Object.assign(document.createElement("td"), { textContent: text }));
    rows.append(tr);
  };
  for (const region of ["WT", "TC", "ET"]) {
    const v = result.volumes_cm3[region];
    addRow([names[region], number(v.before), number(v.after), signed(v.change), percentText(v)]);
  }
  const d = result.diameters_mm;
  if (d.change) {
    // Diameters are given as long × short, so the change column shows the long diameter.
    addRow(["Aksiyel çap (mm)", `${number(d.before.long, 0)}×${number(d.before.short, 0)}`,
            `${number(d.after.long, 0)}×${number(d.after.short, 0)}`, signed(d.change.long, 0), ""]);
  }
  // U+2060 (word joiner) keeps "−" and "%20" on the same line when the sentence wraps.
  $("compare-sentence").textContent = result.sentence.replace(/([+−])%/g, "$1\u2060%");
  $("compare-note").textContent = result.note + (result.same_model ? ""
    : " İki çalışma farklı model dosyalarıyla analiz edildi; farkın bir kısmı modelden gelebilir.");
  $("compare-result").hidden = false;
}

// Same wording as backend/compare.py percent_text.
function percentText(v) {
  if (v.percent === null) return v.note === "yeni" ? "yeni" : "—";
  const pct = Math.round(v.percent);
  return `${pct === 0 ? "" : pct > 0 ? "+" : "−"}%${Math.abs(pct)}`;
}

function closeCompare() {
  state.compare = null;
  $("compare-result").hidden = true;
  $("compare-status").textContent = "";
}

// ---- deleting a case ------------------------------------------------------------
function askDelete() {
  if (!state.current) return;
  for (const open of document.querySelectorAll("dialog[open]")) open.close();   // never two dialogs at once
  $("delete-name").textContent = caseLabel(state.current);
  $("delete-error").hidden = true;
  $("delete-dialog").showModal();
}

async function confirmDelete() {
  const button = $("delete-confirm");
  button.setAttribute("aria-busy", "true");
  try {
    await api(`/api/cases/${state.caseId}`, { method: "DELETE" });
    $("delete-dialog").close();
    openUpload();
    await refreshCaseList();
  } catch (error) {
    $("delete-error").textContent = error.message;
    $("delete-error").hidden = false;
  } finally {
    button.removeAttribute("aria-busy");
  }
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
      // NiiVue's own hotkeys (V: cycle views, C/P: clip planes) would fight ours; "" never matches.
      viewModeHotKey: "",
      clipPlaneHotKey: "",
      cycleClipPlaneHotKey: "",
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
      table.A[layer.value] = state.visible[layer.value] && !state.maskOff ? 255 : 0;
      table.labels[layer.value] = layer.name;
    }
    mask.setColormapLabel(table);
    this.nv.updateGLVolume();
    $("mask-off-note").hidden = !state.maskOff;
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
    label.style.setProperty("--c", layer && state.visible[value] && !state.maskOff ? `rgb(${layer.rgb.join(",")})` : "transparent");
  },
};

// ---- viewer actions (shared by buttons and keyboard) ------------------------
function setSequence(sequence) {
  if (!sequence || sequence === state.sequence) return;
  state.sequence = sequence;
  syncControls();
  viewer.load(state.caseId, sequence);
}

function setView(view) {
  if (!view) return;
  state.view = view;
  syncControls();
  viewer.setView(state.view);
}

function toggleMask() {
  state.maskOff = !state.maskOff;
  viewer.applyLayers();
}

function jumpToLargest() {
  if (state.current?.analysis?.has_tumor) viewer.jump(state.current.analysis.key_mm);
}

// ---- keyboard shortcuts ------------------------------------------------------
const VIEW_KEYS = { a: "axial", c: "coronal", s: "sagittal" };

// Typing into a text box must never switch sequences. Checkboxes, sliders and buttons
// keep shortcuts working, otherwise one click on a layer box would silently disable them.
const NON_TEXT_INPUTS = ["checkbox", "radio", "range", "button", "submit", "reset", "file"];
function isTyping(target) {
  if (target.closest?.("textarea, select, [contenteditable='true']")) return true;
  return target.tagName === "INPUT" && !NON_TEXT_INPUTS.includes(target.type);
}

function toggleHelp() {
  const help = $("shortcut-help");
  if (help.open) help.close();
  else if (!document.querySelector("dialog[open]")) help.showModal();
}

function onKey(event) {
  if (event.ctrlKey || event.metaKey || event.altKey || isTyping(event.target)) return;
  if (event.key === "?") { stop(event); return toggleHelp(); }
  // Viewer keys only when a finished case is on screen and no dialog is open.
  if ($("view-case").hidden || document.querySelector("dialog[open]")) return;
  const key = event.key.toLowerCase();
  if (["1", "2", "3", "4"].includes(key)) setSequence(SEQUENCES[Number(key) - 1]);
  else if (VIEW_KEYS[key]) setView(state.view === VIEW_KEYS[key] ? "multi" : VIEW_KEYS[key]);   // again: back to three
  else if (key === "m") toggleMask();
  else if (key === "g") jumpToLargest();
  else return;
  stop(event);
}

// NiiVue has its own keys on the canvas (M changes what right-drag does, Shift+/ shows
// its version). We listen in the capture phase and stop keys we handled, so they never
// reach the canvas.
function stop(event) {
  event.preventDefault();
  event.stopPropagation();
}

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
    e.target.blur();      // a focused <select> swallows shortcut keys (and type-ahead would switch case)
  });

  $("sequence-control").addEventListener("click", (e) => setSequence(e.target.dataset.sequence));
  $("view-control").addEventListener("click", (e) => setView(e.target.dataset.view));
  $("jump-button").addEventListener("click", jumpToLargest);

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
    let url = `/api/cases/${state.caseId}/report.pdf?t=${Date.now()}`;
    if (state.compare && $("compare-in-report").checked) {
      const other = state.compare.earlier.id === state.caseId ? state.compare.later : state.compare.earlier;
      url += `&compare=${encodeURIComponent(other.id)}`;
    }
    if (tab) tab.location = url; else location.href = url;
  });

  $("save-meta").addEventListener("click", saveMeta);
  for (const id of ["case-patient", "case-date"])
    $(id).addEventListener("input", () => { $("meta-status").textContent = "Kaydedilmedi"; });
  $("compare-button").addEventListener("click", runCompare);
  $("compare-close").addEventListener("click", closeCompare);

  for (const button of document.querySelectorAll('[data-action="delete-case"]')) button.addEventListener("click", askDelete);
  $("delete-confirm").addEventListener("click", confirmDelete);

  $("shortcut-button").addEventListener("click", toggleHelp);
  window.addEventListener("keydown", onKey, true);    // true = capture phase, before NiiVue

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
