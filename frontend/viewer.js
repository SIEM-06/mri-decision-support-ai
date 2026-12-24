// The image side of the workstation: what is shown, and the tools that act on it. Knows nothing about
// the panel; app.js calls it. The parts:
//   viewer-pane.js     one picture area (scan by NiiVue, mask and marks on a canvas above it)
//   viewer-rail.js     the slice slider that shows where the tumour is
//   viewer-3d.js       the 3D view
//   viewer-volumes.js  the scans of one case in memory
//   viewer-change.js   the strip above a change map: region, classes, finding
//   viewer-core.js     calculations without any screen (tested in tests/js)
//
// Events sent on `document`:
//   "neurascan:case-updated"   a correction was saved or removed; detail = the case from the server.
//                              Others may send it too (e.g. stability finished): the viewer listens.
//   "neurascan:side-by-side"   the two-scan view was opened or closed; detail = { open, map } (map: key of the change map)

import { $, LAYERS, SEQUENCES, SEQUENCE_LABEL, api, dateTr, number, state } from "./common.js";
import { isArtificial } from "./format.js";
import { Drawing, PLANES, autoWindow, clamp, linkedPosition, scaleWindow, sliceProfile, updateProfileSlice } from "./viewer-core.js";
import { CHANGE_LAYERS, EARLIER_LAYERS, MAPS, STAYED, changeProfile, changedPoint, earlierMask } from "./change-core.js";
import { changeHeader } from "./viewer-change.js";
import { CHANGE_PARTS, Surface3D } from "./viewer-3d.js";
import { Pane } from "./viewer-pane.js";
import { CaseVolumes } from "./viewer-volumes.js";

const PLANE_NAME = { axial: "Aksiyel", coronal: "Koronal", sagittal: "Sagital" };

// Settings of this module. The ones the panel shares (visible, opacity, maskOff...) are in common.js.
const ui = {
  maskMode: "contour",      // "contour" | "fill"; hidden is state.maskOff, as before
  source: "model",          // whose mask is shown: "model" | "corrected"
  stability: false,
  diameters: false,         // draw the measured diameters
  tool: null,               // null | "measure" | "correct"
  measureFrom: null,        // first click of the ruler being drawn
  brush: { label: 4, size: 6, erase: false },
  lastFlatView: "multi",    // where "D" goes back to
};
let record = null;          // the case on screen, as the server returned it
let volumes = null;         // its CaseVolumes
let edit = null;            // { drawing, profile, before, saving } while correcting
let compare = null;         // { sides, linked, view } while two scans are side by side; with `map` they are aligned
let surface = null;         // the 3D renderer, made on first use
let surfaceKey = "";        // which mask the 3D view was built from

const layersShown = () => LAYERS.map((l) => l.value).filter((v) => state.visible[v]);
const analysisShown = () => (ui.source === "corrected" ? record?.correction?.analysis : null) ?? record?.analysis ?? null;
const swatch = (label) => `rgb(${LAYERS.find((l) => l.value === label).rgb.join(",")})`;
const mapShown = () => compare?.map ?? null;     // the open change map: { key, result, region, visible, ... }
const press = (button, on) => button?.setAttribute("aria-pressed", String(Boolean(on)));

// How a pane draws the mask right now.
function look() {
  const editing = Boolean(edit);
  return {
    labels: state.maskOff ? [] : editing ? LAYERS.map((l) => l.value) : layersShown(),   // never correct what you cannot see
    fill: state.maskOff ? 0 : ui.maskMode === "fill" && !stabilityShown() ? state.opacity : editing ? 0.22 : 0,
    stability: stabilityShown(),
    brush: editing ? { size: ui.brush.size, colour: ui.brush.erase ? "#ecefef" : swatch(ui.brush.label) } : null,
  };
}
// The same for a change map: the old outline on the earlier scan, the three classes on the later one.
const changeLook = (map, isEarlier) => () => ({
  layers: isEarlier ? EARLIER_LAYERS : CHANGE_LAYERS,
  labels: state.maskOff ? [] : isEarlier ? [1] : CHANGE_LAYERS.map((l) => l.value).filter((v) => map.visible[v]),
  fill: ui.maskMode === "fill" && !isEarlier ? state.opacity : 0,        // the earlier tumour itself must stay visible
});
const stabilityShown = () => ui.stability && !edit && !compare && record?.stability?.status === "done";

// ---- controls ------------------------------------------------------------
export function syncControls() {
  const all = (selector, key, value) => {
    for (const button of document.querySelectorAll(`${selector} button`)) press(button, button.dataset[key] === String(value));
  };
  all("#sequence-control", "sequence", state.sequence);
  all("#view-control", "view", state.view);
  all("#verdict-control", "verdict", state.verdict);
  all("#source-control", "source", ui.source);
  all("#brush-control", "brush", ui.brush.erase ? "erase" : "paint");
  all("#label-control", "label", ui.brush.erase ? null : ui.brush.label);
  for (const button of document.querySelectorAll("#viewer-tools [data-mask]"))
    press(button, button.dataset.mask === (state.maskOff ? "off" : ui.maskMode));

  const set = (id, change) => { const element = $(id); if (element) change(element); };
  set("opacity", (e) => { e.value = Math.round(state.opacity * 100); });
  set("opacity-value", (e) => { e.textContent = `%${Math.round(state.opacity * 100)}`; });
  set("mask-off-note", (e) => { e.hidden = !state.maskOff; });

  // The 3D view has no contrast window, and its surfaces are neither outline nor fill.
  for (const button of document.querySelectorAll('#viewer-tools [data-window], #viewer-tools [data-mask="fill"]'))
    button.disabled = state.view === "3d";
  const three = document.querySelector('#view-control [data-view="3d"]');
  if (three) three.disabled = Boolean(edit || (compare && !mapShown()));
  // A change map holds one sequence: the one the two scans were aligned with. Others may be missing in this case.
  const missing = record?.preparation?.missing ?? [];
  for (const button of document.querySelectorAll("#sequence-control button")) {
    const { sequence } = button.dataset, map = mapShown();
    button.disabled = map ? sequence !== map.sequence : missing.includes(sequence);
    button.title = missing.includes(sequence) && !map ? "Bu çekimde yok" : button.disabled ? "Haritada yalnızca hizalanan sekans gösterilir" : "";
    if (map) press(button, sequence === map.sequence);
  }
  set("tool-measure", (e) => { press(e, ui.tool === "measure"); e.disabled = Boolean(edit); });
  set("tool-correct", (e) => { press(e, edit); e.disabled = Boolean(compare); });
  set("tool-stability", (e) => {
    e.hidden = record?.stability?.status !== "done";
    e.disabled = Boolean(edit || compare);
    press(e, stabilityShown());
  });
  set("stability-legend", (e) => { e.hidden = !stabilityShown() || state.view === "3d"; });
  set("mask-source", (e) => { e.hidden = !record?.correction || Boolean(edit || compare); });
  set("jump-button", (e) => {
    e.hidden = mapShown() ? mapShown().peak === null : !record?.analysis?.has_tumor && !compare;
    e.textContent = mapShown() ? "En çok değişen kesit" : "En büyük kesit";
    e.title = mapShown() ? "Değişimin en çok olduğu kesite git (G)" : "Tümörün en büyük olduğu kesite git (G)";
  });
  mapShown()?.header.sync({ ...mapShown(), three: state.view === "3d" });
  set("viewer", (e) => { e.classList.toggle("is-correcting", Boolean(edit)); });
  syncCorrectBar();
  syncMeasureBar();
}

function syncCorrectBar() {
  const bar = $("correct-bar");
  if (!bar) return;
  bar.hidden = !edit;
  if (!edit) return;
  const { drawing, saving, error } = edit;
  $("correct-status").textContent = error ? error : saving ? "Kaydediliyor ve yeniden ölçülüyor"
    : drawing.isDirty ? `Kaydedilmedi · ${drawing.changedCm3 < 0.1 ? "0,1 cm³'den az" : `${number(drawing.changedCm3)} cm³`} değişti` : "Değişiklik yok";
  $("correct-status").classList.toggle("is-error", Boolean(error));
  $("correct-undo").disabled = saving || !drawing.canUndo;
  $("correct-save").disabled = saving || !drawing.isDirty;
  $("correct-cancel").disabled = $("correct-revert").disabled = Boolean(saving);
  $("correct-cancel").textContent = drawing.isDirty ? "Vazgeç" : "Kapat";
  $("correct-revert").hidden = !record?.correction;
  $("brush-size").value = ui.brush.size;
  $("brush-size-value").textContent = `${ui.brush.size} mm`;
}

// ---- main picture ------------------------------------------------------------
let main = null;            // the Pane with the open case
const panes = () => (compare ? compare.sides.map((s) => s.pane) : main ? [main] : []);

// Another picture is on screen, or one was lost: show the message that belongs to it.
const refreshMessage = () => viewer.message(viewer.said);
const paneEvents = { hover: showGhost, move: readout, window: readoutWindow, lost: refreshMessage, toolStart, toolMove, toolEnd };

export const viewer = {
  nv: null,
  ready: null,
  said: "",                 // the last message asked for

  // A lost picture outranks every other message, and stays until the page is reloaded.
  message(text) {
    this.said = text;
    const box = $("viewer-message");
    if (!box) return;
    const lost = state.view === "3d" ? surface?.lost : panes().some((pane) => pane.lost);
    if (lost) text = "Görüntü kartı bağlantısı koptu. Sayfayı yenile.";
    box.textContent = text;
    box.hidden = !text;
  },

  init() {
    if (this.ready) return this.ready;
    if (!document.createElement("canvas").getContext("webgl2")) {
      this.message("Bu tarayıcıda WebGL2 kapalı; görüntüler gösterilemiyor. Ölçümler sağdaki panelde.");
      this.ready = Promise.reject(new Error("WebGL2 yok"));
      this.ready.catch(() => {});
      return this.ready;
    }
    main = new Pane($("pane-main"), look, paneEvents);
    this.nv = main.nv;
    return (this.ready = main.init());
  },

  // Show one sequence of a case with its mask. `jumpTo` (mm) moves the crosshair; without it the
  // position is kept, so switching sequence stays on the same slice.
  async load(caseId, sequence, { jumpTo = null } = {}) {
    if (hasUnsavedCorrection() && caseId !== record?.id) await rescueEdits();
    const token = ++state.loadToken;
    const current = () => token === state.loadToken;
    const fresh = state.current?.id === caseId ? state.current : null;
    if (compare && (jumpTo || caseId !== record?.id)) closeSideBySide();
    if (compare) return showCompareSequence(sequence);
    try { await this.init(); } catch { return; }
    if (!current()) return;
    if (volumes?.caseId !== caseId) openCase(caseId, fresh);
    else if (fresh) record = fresh;

    // A short wait (sequence already in memory) needs no message.
    const slow = setTimeout(() => { if (current()) this.message(`${SEQUENCE_LABEL[sequence] ?? sequence} yükleniyor`); }, 120);
    try {
      const [image, mask] = await Promise.all([volumes.sequence(sequence), edit ? null : loadMask()]);
      if (!current()) return;                      // a newer load superseded this one
      if (mask) main.setMask(mask);
      main.layout = state.view === "3d" ? ui.lastFlatView : state.view;
      main.image ??= image;
      main.show(image, jumpTo ? main.fracOf(jumpTo) : null);
      main.scan.setAttribute("aria-label", `${SEQUENCE_LABEL[sequence] ?? sequence} görüntüsü`);
      this.message("");
      refreshRail();
      refreshModelLines();
      readoutWindow();
      this.setView(state.view);
      syncControls();
      volumes.prefetch();
    } catch (error) {
      if (current() && error.name !== "AbortError") this.message(`Görüntü yüklenemedi: ${error.message ?? error}`);
    } finally {
      clearTimeout(slow);
    }
  },

  // Layer boxes, mask on/off, outline or fill: redrawn on the 2D canvas, no work for the graphics card.
  applyLayers() {
    for (const pane of panes()) pane.requestMarks();
    surface?.setVisible(state.maskOff ? {} : mapShown()?.visible ?? state.visible);
    syncControls();
    if (main?.image) readout(panes()[0], true);
  },

  // The opacity slider is about the filled mask, so using it shows the fill.
  setOpacity(value) {
    state.opacity = value;
    if (ui.maskMode !== "fill") ui.maskMode = "fill";
    this.applyLayers();
  },

  setView(view) {
    if (!main) return;
    if (view === "3d" && (edit || (compare && !mapShown()))) view = state.view = ui.lastFlatView;
    const three = view === "3d";
    $("side-by-side").classList.toggle("is-3d", three);
    $("view-3d").hidden = !three;
    $("pane-main").hidden = three || Boolean(compare);
    if (!three) {
      ui.lastFlatView = view;
      for (const pane of panes()) pane.setLayout(view);
      if (panes()[0]?.image) readout(panes()[0], true);
    } else {
      setTool(null);
      show3D();
      readout(main, true);
    }
    refreshMessage();
    syncControls();
  },

  jump(mm) {
    if (mapShown() && mm) {                       // measured on the later scan, which both sides are aligned to
      if (state.view === "3d") setView(ui.lastFlatView);
      const later = compare.sides[1].pane;
      return later.image && later.moveTo(later.fracOf(mm));
    }
    if (main?.image && mm) main.moveTo(main.fracOf(mm));
  },

  readout,
};

function openCase(caseId, fresh) {
  volumes?.dispose();
  main.clear();
  surface?.clear();
  surfaceKey = "";
  volumes = new CaseVolumes(caseId, { missing: fresh?.preparation?.missing });
  record = fresh;
  edit = null;
  Object.assign(ui, { source: record?.correction ? "corrected" : "model", stability: false, diameters: false, measureFrom: null });
  setTool(null);
}

const maskKey = () => (ui.source === "corrected" && record?.correction ? `seg_corrected#${record.correction.revision ?? record.correction.saved_at}` : "seg");
const loadMask = () => volumes.mask(maskKey().split("#")[0], maskKey());

async function reloadMask() {
  const key = maskKey(), wanted = volumes;
  const mask = await loadMask();
  if (volumes !== wanted || key !== maskKey() || edit) return;
  main.setMask(mask);
  refreshRail();
  refreshModelLines();
  if (state.view === "3d") show3D();
  readout(main, true);
  syncControls();
}

function refreshRail() {
  if (!main?.image) return;
  const analysis = analysisShown();
  const key = !edit && analysis?.key_mm ? clamp(Math.floor(main.fracOf(analysis.key_mm)[2] * main.dims[2]), 0, main.dims[2] - 1) : null;
  main.rail.setProfile(edit?.profile ?? analysis?.slice_profile, main.dims[2], key);
  main.rail.setSlice(main.index("axial"));        // the previous case may have had fewer slices and held it back
}

// Footer: slice, position, label under the crosshair. `quiet`: do not move the other scan along.
function readout(pane = main, quiet = false) {
  if (compare) followLink(pane, quiet);
  const focus = compare ? compare.sides[0].pane : main;
  if (!focus?.image) return;
  document.querySelector(".viewer-foot .hint").hidden = state.view === "3d";     // wheel and right button do nothing there
  if (state.view === "3d") {
    $("readout-slice").textContent = "3B görünüm";
    for (const id of ["readout-mm", "readout-label", "readout-window"]) $(id).hidden = true;
    return;
  }
  for (const id of ["readout-mm", "readout-label", "readout-window"]) $(id).hidden = false;
  const plane = state.view in PLANES ? state.view : "axial";
  const count = focus.dims[PLANES[plane].axis], text = `${PLANE_NAME[plane]} ${focus.index(plane) + 1}/${count}`;
  $("readout-slice").textContent = text;
  if (compare) {
    for (const side of compare.sides) if (side.pane.image && side.slice) side.slice.textContent = `Kesit ${side.pane.index(plane) + 1}/${side.pane.dims[PLANES[plane].axis]}`;
    $("readout-mm").textContent = "";
    $("readout-label").textContent = "";
    if (mapShown()) readoutChange(compare.sides[1].pane);
    return;
  }
  $("readout-mm").textContent = `${focus.mmOf(focus.frac).map((v) => number(v, 0).replace("-", "−")).join(", ")} mm`;
  const { labels, dims } = (edit ? edit.drawing : focus.mask) ?? {};
  const [x, y, z] = ["sagittal", "coronal", "axial"].map((p) => focus.index(p));
  const layer = labels && LAYERS.find((l) => l.value === labels[x + dims[0] * (y + dims[1] * z)]);
  const box = $("readout-label");
  box.textContent = layer?.name ?? "";
  box.style.setProperty("--c", layer && look().labels.includes(layer.value) ? swatch(layer.value) : "transparent");
}

function readoutChange(pane) {
  const { mask, frac } = pane;
  if (!mask) return;
  const [x, y, z] = ["sagittal", "coronal", "axial"].map((p) => pane.index(p));
  const layer = CHANGE_LAYERS.find((l) => l.value === mask.labels[x + mask.dims[0] * (y + mask.dims[1] * z)]);
  $("readout-mm").textContent = `${pane.mmOf(frac).map((v) => number(v, 0).replace("-", "−")).join(", ")} mm`;
  $("readout-label").textContent = layer?.name ?? "";
  $("readout-label").style.setProperty("--c", layer ? `rgb(${layer.rgb.join(",")})` : "transparent");
}

function readoutWindow() {
  const pane = panes()[0];
  if (!pane?.image) return;
  const digits = pane.range[1] - pane.range[0] < 20 ? 2 : 0;
  $("readout-window").textContent = `Pencere ${pane.window.map((v) => number(v, digits).replace("-", "−")).join(" – ")}`;
}

// ---- viewer actions (shared by buttons and keyboard) ------------------------
export function setSequence(sequence) {
  if (!SEQUENCES.includes(sequence) || sequence === state.sequence || mapShown()) return;
  if (record?.preparation?.missing?.includes(sequence)) return;
  state.sequence = sequence;
  syncControls();
  viewer.load(state.caseId, sequence);
}

export function setView(view) {
  if (!view || (view === "3d" && (edit || (compare && !mapShown())))) return;
  state.view = view;
  viewer.setView(view);
  syncControls();
}

export function toggleMask() {
  state.maskOff = !state.maskOff;
  viewer.applyLayers();
}

// "contour" | "fill" | "off"; without an argument: the next one.
export function setMaskMode(mode) {
  const order = ["contour", "fill", "off"];
  mode ??= order[(order.indexOf(state.maskOff ? "off" : ui.maskMode) + 1) % 3];
  state.maskOff = mode === "off";
  if (!state.maskOff) ui.maskMode = mode;
  viewer.applyLayers();
}

export function jumpToLargest() {
  if (mapShown()) return jumpToChange();
  if (compare) return compare.sides.forEach((side) => side.toLargest());
  if (state.view === "3d") setView(ui.lastFlatView);
  viewer.jump(analysisShown()?.key_mm);
}

function changeWindow(kind) {
  for (const pane of panes()) {
    if (!pane.image) continue;
    const next = {
      auto: () => autoWindow(pane.sliceValues()),
      narrow: () => scaleWindow(pane.window, 0.8, pane.range),
      wide: () => scaleWindow(pane.window, 1.25, pane.range),
      reset: () => pane.image.opening,
    }[kind]?.();
    if (next) pane.setWindow(next);
  }
}

// ---- whose mask, and how stable it is ------------------------------------------
async function setSource(source) {
  if (!source || source === ui.source) return;
  ui.source = source;
  syncControls();
  try { await reloadMask(); } catch (error) { viewer.message(`Maske yüklenemedi: ${error.message}`); }
}

export async function setStabilityVisible(visible) {
  ui.stability = Boolean(visible) && record?.stability?.status === "done";
  if (ui.stability && !main.stability) {
    const wanted = volumes;
    try {
      const layer = await volumes.mask("stability");
      if (volumes === wanted) main.stability = layer;
    } catch (error) {
      ui.stability = false;
      viewer.message(`Kararsızlık haritası yüklenemedi: ${error.message}`);
    }
  }
  main?.maskChanged();
  syncControls();
}

// A case changed on the server: here (correction) or in the panel (stability finished, new label...).
function adopt(changed) {
  if (!changed || changed.id !== record?.id) return;
  const before = maskKey(), had = Boolean(record.correction);
  record = changed;
  if (edit) return syncControls();
  if (Boolean(changed.correction) !== had) ui.source = changed.correction ? "corrected" : "model";
  if (changed.stability?.status !== "done" && main) { ui.stability = false; main.stability = null; }
  if (maskKey() !== before) return reloadMask().catch((error) => viewer.message(`Maske yüklenemedi: ${error.message}`));
  syncControls();
}

// ---- 3D ----------------------------------------------------------------------
async function show3D() {
  if (mapShown()) return showChange3D();
  if (!main?.image || !main.mask || surface?.lost) return;
  const mask = main.mask, wanted = volumes, key = `${wanted.caseId}/${maskKey()}`;
  try {
    if (surfaceKey !== key) {
      viewer.message("3B görünüm hazırlanıyor");
      // T1 shows the folds of the brain's surface best. Two frames: let the message appear first.
      const scan = await wanted.sequence("t1").catch(() => main.image);
      await new Promise((done) => requestAnimationFrame(() => setTimeout(done)));
      if (wanted !== volumes || state.view !== "3d") return viewer.message("");
      surface ??= new Surface3D($("gl3d"), document.querySelector("#view-3d .letters"), refreshMessage);
      surface.setScene(scan.img2RAS(), mask);
      surfaceKey = key;
      viewer.message("");
    }
    surface.setVisible(state.maskOff ? {} : state.visible);
  } catch (error) {
    viewer.message(`3B görünüm hazırlanamadı: ${error.message}`);
  }
}

async function showChange3D() {
  const map = mapShown(), later = compare.sides[1].pane, key = `${map.key}/${map.region}`;
  if (!later.mask || surface?.lost) return;
  try {
    if (surfaceKey !== key) {
      viewer.message("3B görünüm hazırlanıyor");
      await new Promise((done) => requestAnimationFrame(() => setTimeout(done)));
      if (mapShown() !== map || state.view !== "3d" || !later.mask) return;
      surface ??= new Surface3D($("gl3d"), document.querySelector("#view-3d .letters"), refreshMessage);
      surface.setScene(map.scan.img2RAS(), later.mask, CHANGE_PARTS);
      surfaceKey = key;
      viewer.message("");
    }
    surface.setVisible(state.maskOff ? {} : map.visible);
  } catch (error) {
    viewer.message(`3B görünüm hazırlanamadı: ${error.message}`);
  }
}

// ---- tools: ruler -----------------------------------------------------------
function setTool(tool) {
  ui.tool = tool;
  ui.measureFrom = null;
  for (const pane of panes()) {
    pane.tool = tool === "correct" ? "draw" : tool;
    pane.rulers = pane.rulers.filter((r) => !r.open);
    for (const ruler of pane.rulers) ruler.selected = false;
    pane.element.dataset.tool = pane.tool ?? "";
    if (pane.image) pane.requestDraw();
  }
  syncControls();
}

function toggleMeasure() {
  if (edit) return;
  if (state.view === "3d") setView(ui.lastFlatView);
  setTool(ui.tool === "measure" ? null : "measure");
}

const allRulers = () => panes().flatMap((pane) => pane.rulers.filter((r) => !r.open).map((ruler) => ({ pane, ruler })));

function selectRuler(ruler) {
  for (const entry of allRulers()) entry.ruler.selected = entry.ruler === ruler;
  panes().forEach((pane) => pane.requestMarks());
  syncMeasureBar();
}

function deleteRuler(ruler) {
  for (const pane of panes()) { pane.rulers = pane.rulers.filter((r) => r !== ruler); pane.requestMarks(); }
  syncMeasureBar();
}

// Two clicks, or press - drag - release: both feel natural, both work.
function toolStart(pane, hit) {
  if (ui.tool === "correct") return brushStart(pane, hit);
  if (ui.measureFrom && (ui.measureFrom.pane !== pane || ui.measureFrom.hit.plane !== hit.plane || ui.measureFrom.hit.index !== hit.index)) cancelRuler();
  if (ui.measureFrom) return;
  const near = pane.rulerNear(hit);
  if (near) return selectRuler(near);
  selectRuler(null);
  ui.measureFrom = { pane, hit, clicked: false };
  pane.rulers.push(Object.assign(pane.ruler(hit, hit), { open: true }));
}

function toolMove(pane, hit, down) {
  if (ui.tool === "correct") return down && brushMove(pane, hit);
  const from = ui.measureFrom;
  if (!from || from.pane !== pane || from.hit.plane !== hit.plane) return;
  Object.assign(pane.rulers.at(-1), pane.ruler(from.hit, hit));
}

function toolEnd(pane, hit, first) {
  if (ui.tool === "correct") return brushEnd();
  const from = ui.measureFrom;
  if (!from || !hit || from.pane !== pane) return;
  const moved = Math.hypot(hit.px[0] - first.px[0], hit.px[1] - first.px[1]) > 6;
  if (!from.clicked && !moved) { from.clicked = true; return; }           // first click done, wait for the second
  const ruler = Object.assign(pane.rulers.at(-1), pane.ruler(from.hit, hit));
  ui.measureFrom = null;
  if (ruler.mm < 0.5) return deleteRuler(ruler);
  delete ruler.open;
  selectRuler(ruler);
}

function cancelRuler() {
  if (!ui.measureFrom) return false;
  const { pane } = ui.measureFrom;
  pane.rulers = pane.rulers.filter((r) => !r.open);
  pane.requestMarks();
  ui.measureFrom = null;
  return true;
}

function syncMeasureBar() {
  const bar = $("measure-bar");
  if (!bar) return;
  bar.hidden = ui.tool !== "measure";
  if (bar.hidden) return;
  const rulers = allRulers();
  $("measure-status").textContent = rulers.length ? "" : "İki noktaya tıkla";
  $("ruler-list").replaceChildren(...rulers.map(({ pane, ruler }, i) => {
    const chip = document.createElement("span");
    chip.className = `chip-ruler${ruler.selected ? " is-selected" : ""}`;
    const go = button(`${number(ruler.mm)} mm`, () => {
      pane.goToSlice(ruler.plane, ruler.index);
      selectRuler(ruler);
    }, `${i + 1}. ölçüm, ${PLANE_NAME[ruler.plane].toLocaleLowerCase("tr")} kesit ${ruler.index + 1}: kesite git`);
    const remove = button("×", () => deleteRuler(ruler), `${i + 1}. ölçümü sil`);
    chip.append(go, remove);
    return chip;
  }));
  const lines = compare ? [] : diameterSets();
  $("diameter-toggle").hidden = !lines.length;
  $("diameter-lines").checked = ui.diameters;
  $("diameter-jumps").replaceChildren(...(ui.diameters ? lines : []).map((set) =>
    button(`${set.name} ${number(set.d.long, 0)} × ${number(set.d.short, 0)} mm`, () => main.goToSlice("axial", set.d.slice_index), `${set.name} çap çizgilerinin kesitine git`)));
}

function button(text, action, label) {
  const element = Object.assign(document.createElement("button"), { type: "button", textContent: text, title: label });
  element.setAttribute("aria-label", `${text === "×" ? "" : `${text}. `}${label}`);
  element.addEventListener("click", action);
  return element;
}

// The diameters of the measurements on screen (older cases have no line positions).
function diameterSets() {
  const analysis = analysisShown();
  return [["Tüm tümör", analysis?.diameters_mm], ["Kontrast tutan", analysis?.et_diameters_mm]]
    .filter(([, d]) => d?.line_long_mm && d.line_short_mm).map(([name, d]) => ({ name, d }));
}

function refreshModelLines() {
  if (!main?.image) return;
  main.modelLines = !ui.diameters || edit ? [] : diameterSets().flatMap(({ name, d }) =>
    [[d.line_long_mm, `${name} ${number(d.long, 0)} mm`], [d.line_short_mm, `${number(d.short, 0)} mm`]].map(([ends, text]) => {
      const [p, q] = ends.map((mm) => main.fracOf(mm));
      return { plane: "axial", index: clamp(Math.floor(p[2] * main.dims[2]), 0, main.dims[2] - 1), p, q, text };
    }));
  main.requestMarks();
}

// ---- tools: correcting ---------------------------------------------------------
export const hasUnsavedCorrection = () => Boolean(edit?.drawing.isDirty);

async function startCorrection() {
  if (edit || compare || !main?.mask || main.lost || record?.status !== "done") return;
  if (state.view === "3d") setView(ui.lastFlatView);
  if (record.correction && ui.source !== "corrected") await setSource("corrected");   // go on from the latest drawing
  const { labels, dims, spacing, image } = main.mask;
  const drawing = new Drawing(labels, dims, spacing);
  edit = { drawing, profile: sliceProfile(labels, dims, spacing), before: main.mask, saving: false, error: "" };
  main.mask = { labels: drawing.labels, dims, spacing, image };
  state.maskOff = false;
  ui.brush.erase = false;         // always start with the brush, never with a forgotten eraser
  main.maskChanged();
  refreshRail();
  refreshModelLines();
  setTool("correct");
}

function brushStart(pane, hit) {
  if (!edit || edit.saving) return;
  if (state.maskOff) { state.maskOff = false; syncControls(); }
  edit.error = "";
  edit.drawing.begin();
  edit.touched = new Set();
  edit.at = pane.voxelAt(hit);
  edit.drawing.stamp(hit.plane, hit.index, ...edit.at, ui.brush.size, ui.brush.erase ? 0 : ui.brush.label);
  pane.maskChanged();
}

function brushMove(pane, hit) {
  if (!edit?.drawing.open) return;
  const to = pane.voxelAt(hit);
  edit.drawing.line(hit.plane, hit.index, edit.at, to, ui.brush.size, ui.brush.erase ? 0 : ui.brush.label);
  edit.at = to;
  pane.maskVersion++;             // drawn with the next frame, however many pointer events arrive before it
}

function brushEnd() {
  if (!edit?.drawing.open) return;
  const touched = slicesOf(edit.drawing.open);
  edit.drawing.commit();
  afterEdit(touched);
}

function undo() {
  if (!edit || edit.saving) return false;
  const touched = slicesOf(edit.drawing.strokes.at(-1) ?? new Map());
  if (edit.drawing.undo()) afterEdit(touched);
  return true;
}

const slicesOf = (stroke) => { const page = edit.drawing.dims[0] * edit.drawing.dims[1]; return new Set([...stroke.keys()].map((at) => Math.floor(at / page))); };

function afterEdit(touched) {
  const { drawing, profile } = edit;
  for (const z of touched) updateProfileSlice(profile, drawing.labels, drawing.dims, drawing.spacing, z);
  main.maskChanged();
  refreshRail();
  readout(main, true);
  syncControls();
}

function leaveCorrection() {
  main.mask = edit.before;
  edit = null;
  main.maskChanged();
  setTool(null);
  refreshRail();
  refreshModelLines();
  syncControls();
}

// app.js already asked "leave without saving?", or deleted the case; drop the edits without asking twice.
export function discardCorrection() {
  if (edit) leaveCorrection();
}

async function cancelCorrection() {
  if (!edit || edit.saving) return;
  if (hasUnsavedCorrection()) {
    const answer = await ask("Düzeltme kaydedilmedi", "Çıkarsan yaptığın değişiklikler silinir.",
      [["stay", "Düzeltmeye dön"], ["leave", "Kaydetmeden çık", "btn-danger"]]);
    if (answer !== "leave" || !edit) return;
  }
  leaveCorrection();
}

// The user opened another case with unsaved edits (the panel should ask first; this is the safety net).
async function rescueEdits() {
  let answer = "";
  while (!answer)                 // Esc is no answer to this question
    answer = await ask("Önceki vakada kaydedilmemiş düzeltme var", `${record?.name ?? "Vaka"} üzerindeki düzeltmeyi kaydetmek ister misin?`,
      [["save", "Kaydet", "btn-primary"], ["leave", "Kaydetme", "btn-danger"]], "");
  if (answer === "leave") { edit = null; return; }
  if (!(await saveCorrection())) {
    const error = edit?.error;
    edit = null;
    await ask("Düzeltme kaydedilemedi", error || "Bilinmeyen hata.", [["ok", "Tamam"]]);
  }
}

export async function saveCorrection() {
  if (!edit || edit.saving || !edit.drawing.isDirty) return false;
  const mine = edit, caseId = record.id;          // both can be gone by the time the server answers
  Object.assign(mine, { saving: true, error: "" });
  syncControls();
  try {
    // NiiVue writes the header of the model's own mask and turns our RAS order back into the file's order.
    const body = await mine.before.image.saveToUint8Array("duzeltme.nii", mine.drawing.labels);
    const saved = await api(`/api/cases/${caseId}/correction`, {
      method: "PUT", headers: { "Content-Type": "application/octet-stream" }, body,
    });
    if (edit === mine) leaveCorrection();
    if (record?.id === caseId) ui.source = "corrected";
    await publish(saved);
    return true;
  } catch (error) {
    if (edit === mine) Object.assign(edit, { saving: false, error: `Kaydedilemedi: ${error.message}` });
    syncControls();
    return false;
  }
}

// Remove the saved correction: the model's own drawing and numbers count again.
export async function revertCorrection() {
  if (!record?.correction || edit?.saving) return false;
  const answer = await ask("Kayıtlı düzeltme silinsin mi?", "Modelin kendi çizimine ve ölçümlerine dönülür. Silinen düzeltme geri getirilemez.",
    [["stay", "Vazgeç"], ["delete", "Düzeltmeyi sil", "btn-danger"]]);
  if (answer !== "delete") return false;
  try {
    const changed = await api(`/api/cases/${record.id}/correction`, { method: "DELETE" });
    if (edit) leaveCorrection();
    ui.source = "model";
    await publish(changed);
    return true;
  } catch (error) {
    if (edit) edit.error = error.message;
    else viewer.message(`Düzeltme silinemedi: ${error.message}`);
    syncControls();
    return false;
  }
}

async function publish(changed) {
  const open = changed.id === record?.id;
  if (open) record = changed;
  if (state.current?.id === changed.id) state.current = changed;
  document.dispatchEvent(new CustomEvent("neurascan:case-updated", { detail: changed }));
  if (open) await reloadMask();
}

// A question in our own dialog. Resolves with the chosen value; Esc gives the first (harmless) one.
function ask(title, text, choices, onEscape = choices[0][0]) {
  const dialog = $("viewer-dialog");
  $("viewer-dialog-title").textContent = title;
  $("viewer-dialog-text").textContent = text;
  $("viewer-dialog-actions").replaceChildren(...choices.map(([value, label, style = ""]) =>
    Object.assign(document.createElement("button"), { value, textContent: label, className: `btn ${style}` })));
  return new Promise((resolve) => {
    dialog.returnValue = "";
    dialog.addEventListener("close", () => resolve(dialog.returnValue || onEscape), { once: true });
    dialog.showModal();
  });
}

// ---- two scans side by side --------------------------------------------------------
// `earlierCase` and `laterCase` are cases as the server returns them. The scans are not registered to
// each other, so nothing here pretends that two slices show the same place.
export async function openSideBySide(earlierCase, laterCase) {
  if (hasUnsavedCorrection() || edit) {
    await cancelCorrection();
    if (edit) return false;
  }
  try { await viewer.init(); } catch { return false; }
  if (compare) closeSideBySide();
  if (state.view === "3d") state.view = ui.lastFlatView;
  setTool(null);
  const token = ++state.loadToken, box = $("side-by-side"), before = state.view;
  box.replaceChildren(compareHeader());
  const row = box.appendChild(Object.assign(document.createElement("div"), { className: "compare-row" }));
  compare = { before, linked: true, anchors: null, leader: null, sides: [compareSide(row, earlierCase, "Önceki"), compareSide(row, laterCase, isArtificial(laterCase) ? "YAPAY sonraki" : "Sonraki")] };
  const mine = compare;
  state.view = "axial";
  box.hidden = false;
  $("view-3d").hidden = $("pane-main").hidden = true;
  syncControls();
  announce(true);
  viewer.message("Çekimler yükleniyor");
  try {
    await Promise.all(mine.sides.map((side) => side.pane.init()));
    await Promise.all(mine.sides.map(async (side) => {
      const corrected = side.record.correction;
      const [image, mask] = await Promise.all([
        side.volumes.sequence(state.sequence),
        side.volumes.mask(corrected ? "seg_corrected" : "seg", corrected ? `seg_corrected#${corrected.revision ?? corrected.saved_at}` : "seg"),
      ]);
      if (compare !== mine) return;
      const { pane, analysis } = side;
      pane.mask = mask;
      pane.image = image;
      pane.show(image, analysis?.key_mm ? pane.fracOf(analysis.key_mm) : [0.5, 0.5, 0.5]);
      pane.rail.setProfile(analysis?.slice_profile, pane.dims[2], analysis?.key_mm ? pane.index("axial") : null);
    }));
    if (compare !== mine || token !== state.loadToken) return compare === mine;
    anchorLink();
    viewer.setView("axial");
    readoutWindow();
    viewer.message("");
    mine.sides.forEach((side) => side.volumes.prefetch());
    return true;
  } catch (error) {
    if (compare === mine) viewer.message(`Çekimler yan yana açılamadı: ${error.message}`);
    return false;
  }
}

export function closeSideBySide() {
  if (!compare) return;
  for (const { pane, volumes: own } of compare.sides) {
    if (own !== volumes) own.dispose();
    pane.destroy();
  }
  if (compare.map) {
    compare.map.files.dispose();
    ui.maskMode = compare.map.maskMode;
    $("canvas-wrap").style.removeProperty("--change-head");
  }
  state.view = compare.before;
  compare = null;
  $("side-by-side").hidden = true;
  $("side-by-side").replaceChildren();
  $("side-by-side").classList.remove("is-map", "is-3d");
  $("pane-main").hidden = false;
  viewer.message("");
  setTool(null);
  viewer.setView(state.view);
  announce(false);
  // The sequence may have been changed meanwhile.
  if (record) viewer.load(record.id, state.sequence);
}

const announce = (open) => document.dispatchEvent(new CustomEvent("neurascan:side-by-side", { detail: { open, map: open ? mapShown()?.key ?? null : null } }));

function compareHeader() {
  const header = Object.assign(document.createElement("div"), { className: "compare-head" });
  const warning = Object.assign(document.createElement("strong"), { textContent: "Çekimler hizalanmadı" });
  warning.title = "İki çekim birbirine çakıştırılmadı: yan yana duran kesitler aynı yeri göstermeyebilir.";
  const link = Object.assign(document.createElement("label"), { className: "check" });
  const box = Object.assign(document.createElement("input"), { type: "checkbox", checked: true });
  link.append(box, " Bağlı kaydır");
  link.title = "Bir tarafı kaydırınca öteki de aynı mesafe kadar kayar";
  box.addEventListener("change", () => { compare.linked = box.checked; anchorLink(); });
  const close = Object.assign(document.createElement("button"), { type: "button", className: "btn btn-small", textContent: "Tek görüntüye dön" });
  close.addEventListener("click", closeSideBySide);
  header.append(warning, link, close);
  return header;
}

function compareSide(row, item, role, draw = look) {
  const side = document.createElement("section");
  side.className = "compare-side";
  side.innerHTML = `<header><strong></strong><span class="role"></span><span class="slice num"></span></header>
    <div class="pane"><div class="rail"></div><div class="pane-view"><canvas class="scan" tabindex="0" role="application"></canvas><canvas class="marks" aria-hidden="true"></canvas></div></div>`;
  const date = item.study_date ? dateTr(item.study_date) : "Tarih yok";
  side.querySelector("strong").textContent = date;
  const roleText = item.correction ? `${role} · düzeltilmiş maske` : role;
  side.querySelector(".role").textContent = roleText;
  side.querySelector("header").title = item.name;
  side.querySelector("canvas.scan").setAttribute("aria-label", `${date}: ${role}`);
  side.querySelector("canvas.scan").setAttribute("aria-describedby", "canvas-help");
  row.append(side);
  const pane = new Pane(side.querySelector(".pane"), draw, paneEvents);
  pane.rail.element.setAttribute("aria-label", `${date}: aksiyel kesit`);
  const analysis = item.correction?.analysis ?? item.analysis;
  return {
    record: item, date, roleText, pane, analysis, element: side, slice: side.querySelector(".slice"),
    volumes: volumes?.caseId === item.id && !volumes.closed ? volumes : new CaseVolumes(item.id, { missing: item.preparation?.missing }),
    toLargest() {
      if (pane.image && analysis?.key_mm) pane.moveTo(pane.fracOf(analysis.key_mm), { silent: true });
      anchorLink();
    },
  };
}

// Remember where both sides are now; from here on they move by the same millimetres.
function anchorLink() {
  if (compare?.sides.every((s) => s.pane.image)) compare.anchors = compare.sides.map(({ pane }) => pane.frac.map((v, k) => v * lengths(pane)[k]));
}
const lengths = (pane) => pane.dims.map((n, k) => n * pane.image.pixDimsRAS[k + 1]);

function followLink(pane, quiet) {
  if (mapShown()) {                               // aligned: the same position is the same place
    const other = compare.sides.find((s) => s.pane !== pane)?.pane;
    if (!quiet && other?.image) other.moveTo(pane.frac, { silent: true });
    return;
  }
  if (quiet || !compare.linked || !compare.anchors) return;
  const from = compare.sides.findIndex((s) => s.pane === pane), other = compare.sides[1 - from]?.pane;
  if (from < 0 || !other?.image) return;
  const now = pane.frac.map((v, k) => v * lengths(pane)[k]);
  const target = linkedPosition(compare.anchors[1 - from], compare.anchors[from], now);
  other.moveTo(target.map((v, k) => v / lengths(other)[k]), { silent: true });
}

async function showCompareSequence(sequence) {
  const mine = compare;
  if (mine.map) return;
  try {
    await Promise.all(mine.sides.map(async ({ pane, volumes: own }) => {
      const image = await own.sequence(sequence);
      if (compare === mine && state.sequence === sequence) pane.show(image);
    }));
    readoutWindow();
  } catch (error) {
    if (compare === mine) viewer.message(`Görüntü yüklenemedi: ${error.message}`);
  }
}

// ---- change map ----------------------------------------------------------------------
// Two scans of one patient laid over each other by the server. Both pictures are on the grid of the later scan, so
// the same position is the same place in the head. ``map``: { key, result, sequence }, cases as from the server.
export async function openChangeMap(map, earlierCase, laterCase) {
  if (edit) {
    await cancelCorrection();
    if (edit) return false;
  }
  try { await viewer.init(); } catch { return false; }
  if (compare) closeSideBySide();
  setTool(null);
  const before = state.view, box = $("side-by-side");
  ++state.loadToken;                              // a scan still loading for the single picture must not interrupt
  const shown = {
    key: map.key, result: map.result, sequence: map.sequence, region: "WT", visible: { 1: true, 2: true, 3: true },
    blinking: false, peak: null, maskMode: ui.maskMode, scan: null, aligned: null,
    files: new CaseVolumes(map.key, { base: `/api/change/${encodeURIComponent(map.key)}/volumes` }),
  };
  shown.header = changeHeader(map.result, {
    region: showChangeRegion, blink: toggleBlink, focus: (focus) => viewer.jump(focus.key_mm),
    toggle(label) { shown.visible[label] = !shown.visible[label]; viewer.applyLayers(); },
  });
  const row = Object.assign(document.createElement("div"), { className: "compare-row" });
  box.replaceChildren(shown.header.element, row);
  box.classList.add("is-map");
  // The 3D view keeps clear of the strip above it, however many lines that takes.
  new ResizeObserver(([entry]) => $("canvas-wrap").style.setProperty("--change-head", `${Math.ceil(entry.target.offsetHeight)}px`)).observe(shown.header.element);
  compare = { before, linked: true, anchors: null, map: shown, sides: [
    compareSide(row, earlierCase, "Önceki, sonrakinin üzerine hizalandı", changeLook(shown, true)),
    compareSide(row, laterCase, isArtificial(laterCase) ? "YAPAY sonraki, değişim haritasıyla" : "Sonraki, değişim haritasıyla", changeLook(shown, false)),
  ] };
  const mine = compare, [earlier, later] = compare.sides;
  state.view = "axial";
  state.maskOff = false;
  ui.maskMode = "fill";
  box.hidden = false;
  $("view-3d").hidden = $("pane-main").hidden = true;
  syncControls();
  announce(true);
  viewer.message("Değişim haritası yükleniyor");
  try {
    await Promise.all([earlier.pane.init(), later.pane.init()]);
    const [aligned, scan] = await Promise.all([shown.files.sequence("earlier_aligned"), later.volumes.sequence(map.sequence)]);
    if (compare !== mine) return false;
    Object.assign(shown, { aligned, scan });
    earlier.pane.show(aligned, [0.5, 0.5, 0.5]);
    later.pane.show(scan, [0.5, 0.5, 0.5]);
    earlier.pane.head = later.pane.head;          // the same cut-out, so both heads are equally large
    if (!(await showChangeRegion("WT")) || compare !== mine) return false;
    viewer.setView("axial");
    jumpToChange();
    readoutWindow();
    viewer.message("");
    later.pane.scan.focus({ preventScroll: true });
    return true;
  } catch (error) {
    if (compare === mine) viewer.message(`Değişim haritası açılamadı: ${error.message}`);
    return false;
  }
}

async function showChangeRegion(region) {
  const map = mapShown(), [earlier, later] = compare.sides;
  let layer;
  try {
    layer = await map.files.mask(MAPS[region].file);
  } catch (error) {
    if (mapShown() === map) viewer.message(`Harita yüklenemedi: ${error.message}`);
    return false;
  }
  if (mapShown() !== map) return false;
  const { labels, dims, spacing } = layer, { areas, peak } = changeProfile(labels, dims, spacing);
  Object.assign(map, { region, peak });
  later.pane.setMask(layer);
  earlier.pane.setMask({ labels: earlierMask(labels), dims, spacing });
  const parts = [...CHANGE_LAYERS].sort((a, b) => (a.value === STAYED) - (b.value === STAYED))
    .map((l) => ({ values: areas[l.value], colour: `rgb(${l.rgb.map((v) => Math.round(v * (l.strength ?? 1))).join(",")})` }));
  for (const { pane } of compare.sides) pane.rail.setParts(parts, peak);
  if (state.view === "3d") show3D();
  readout(later.pane, true);
  syncControls();
  return true;
}

// The slice with the most change, at a changed place on it.
function jumpToChange() {
  const map = mapShown(), later = compare.sides[1].pane;
  if (state.view === "3d") setView(ui.lastFlatView);
  if (map.peak === null || !later.mask) return;
  const { labels, dims } = later.mask, [x, y] = changedPoint(labels, dims, map.peak);
  later.moveTo([(x + 0.5) / dims[0], (y + 0.5) / dims[1], (map.peak + 0.5) / dims[2]]);
}

// The right picture shows the earlier scan in the same place, and back: the eye catches what moves.
function toggleBlink() {
  const map = mapShown(), later = compare.sides[1];
  if (!map.scan || state.view === "3d") return;
  map.blinking = !map.blinking;
  later.pane.show(map.blinking ? map.aligned : map.scan);
  later.element.classList.toggle("is-blinking", map.blinking);
  later.element.querySelector(".role").textContent = map.blinking ? "Şimdi ÖNCEKİ çekim" : later.roleText;
  later.element.querySelector("header strong").textContent = compare.sides[map.blinking ? 0 : 1].date;
  syncControls();
}

function showGhost(pane, hit) {
  if (!mapShown()) return;
  const other = compare.sides.find((s) => s.pane !== pane)?.pane;
  if (!other || (!hit && !other.ghost)) return;
  other.ghost = hit && { plane: hit.plane, frac: hit.frac };
  other.requestMarks();
}

export const changeMapOpen = () => mapShown()?.key ?? null;

// ---- keyboard --------------------------------------------------------------------
// app.js calls this for every key it does not use itself; true = handled here.
// Call it before throwing away Ctrl combinations: Ctrl+Z is undo while correcting.
export function viewerKey(event) {
  if (!main || $("view-case")?.hidden || document.querySelector("dialog[open]")) return false;
  const target = event.target;
  if (target?.closest?.("textarea, select, [contenteditable='true'], input:not([type='checkbox'], [type='range'], [type='radio'])")) return false;
  if ((event.ctrlKey || event.metaKey) && !event.altKey && !event.shiftKey && event.key.toLowerCase() === "z") return undo();
  if (event.ctrlKey || event.metaKey || event.altKey) return false;

  const key = event.key.length === 1 ? event.key.toLowerCase() : event.key;
  if (key === "b" && mapShown()) { toggleBlink(); return true; }
  if (key === "d") { if (!edit && (!compare || mapShown())) setView(state.view === "3d" ? ui.lastFlatView : "3d"); return true; }
  if (key === "o") { setMaskMode(); return true; }
  if (key === "l") { toggleMeasure(); return true; }
  if (key === "e") { if (edit) cancelCorrection(); else startCorrection(); return true; }
  if (key === "Escape") {
    if (cancelRuler()) return true;
    if (edit) { cancelCorrection(); return true; }
    if (ui.tool) { setTool(null); return true; }
    return false;
  }
  if (edit && key === "x") { ui.brush.erase = !ui.brush.erase; main.requestMarks(); syncControls(); return true; }
  if (edit && ["+", "=", "-"].includes(key)) { setBrushSize(ui.brush.size + (key === "-" ? -1 : 1)); return true; }
  if (ui.tool === "measure" && (key === "Delete" || key === "Backspace")) {
    const rulers = allRulers();
    const chosen = rulers.find((r) => r.ruler.selected) ?? rulers.at(-1);
    if (chosen) deleteRuler(chosen.ruler);
    return true;
  }
  return arrowKey(key, target);
}

// Arrows and page keys belong to the picture that has the focus (the rail handles its own).
function arrowKey(key, target) {
  if (target?.id === "gl3d") {
    const turn = { ArrowLeft: [-0.12, 0], ArrowRight: [0.12, 0], ArrowUp: [0, -0.12], ArrowDown: [0, 0.12] }[key];
    if (key === "Home") surface?.reset();
    else if (turn) surface?.turn(...turn);
    else return false;
    return true;
  }
  const pane = panes().find((p) => p.scan === target);
  if (!pane?.image) return false;
  const plane = state.view in PLANES ? state.view : pane.plane;
  const now = pane.index(plane), model = plane === "axial" ? pane.rail.model : null;
  const last = pane.dims[PLANES[plane].axis] - 1;
  const next = { ArrowUp: now + 1, ArrowDown: now - 1, PageUp: now + 10, PageDown: now - 10, Home: model?.first ?? 0, End: model?.last ?? last }[key];
  if (next === undefined) return false;
  pane.goToSlice(plane, next);
  return true;
}

function setBrushSize(size) {
  ui.brush.size = clamp(size, 1, 30);
  main?.requestMarks();
  syncControls();
}

// ---- wiring of the controls that belong to the viewer -----------------------------
// (sequence, view, "En büyük kesit" and the layer boxes are wired in app.js)
function wire() {
  const on = (id, type, action) => $(id)?.addEventListener(type, action);
  const pick = (action) => (event) => { const found = event.target.closest("button"); if (found && !found.disabled) action(found.dataset); };
  on("viewer-tools", "click", pick((data) => {
    if (data.mask) setMaskMode(data.mask);
    if (data.window) changeWindow(data.window);
  }));
  on("tool-measure", "click", toggleMeasure);
  on("tool-correct", "click", () => (edit ? cancelCorrection() : startCorrection()));
  on("tool-stability", "click", () => setStabilityVisible(!ui.stability));
  on("source-control", "click", pick((data) => setSource(data.source)));

  on("brush-control", "click", pick((data) => { ui.brush.erase = data.brush === "erase"; syncControls(); }));
  on("label-control", "click", pick((data) => { Object.assign(ui.brush, { label: Number(data.label), erase: false }); syncControls(); }));
  on("brush-size", "input", (event) => setBrushSize(Number(event.target.value)));
  on("correct-undo", "click", undo);
  on("correct-cancel", "click", cancelCorrection);
  on("correct-save", "click", saveCorrection);
  on("correct-revert", "click", revertCorrection);

  on("measure-close", "click", () => setTool(null));
  on("diameter-lines", "change", (event) => { ui.diameters = event.target.checked; refreshModelLines(); syncMeasureBar(); });

  document.addEventListener("neurascan:case-updated", (event) => adopt(event.detail));
  window.addEventListener("beforeunload", (event) => { if (hasUnsavedCorrection()) event.preventDefault(); });
}
if (typeof document !== "undefined") wire();
