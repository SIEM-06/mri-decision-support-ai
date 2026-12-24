// NeuraScan frontend. Plain ES modules, no build step.
//
//   app.js      - which screen is shown, leaving a case safely, reports, deleting, keyboard   (this file)
//   start.js    - start screen: sample patient, prepared files, stored cases
//   import.js   - a scan from the hospital: sending it, which series is which sequence   (helpers: import-core.js)
//   panel.js    - the panel beside the images: findings, measurements, review, study info
//   change.js   - the change map in the panel (helpers: change-core.js)       exports.js - JSON, FHIR, DICOM
//   followup.js - comparison and timeline            quality.js - model results and stability
//   charts.js   - the two SVG charts                 format.js  - pure helpers (tested in tests/js)
//   viewer.js   - the images (NiiVue)                common.js  - shared state, API client
//
// The address bar holds the open case (#/vaka/<id>), so reloading the page
// brings you back to the same case.

import { $, SEQUENCES, api, busy, el, say, state } from "./common.js";
import { toggleMap } from "./change.js";
import { wireExports } from "./exports.js";
import { canRetry, caseLabel, duration, effectiveAnalysis, isRawStage, stageSteps } from "./format.js";
import { comparedCaseId, renderFollowup, resetFollowup, wireFollowup } from "./followup.js";
import { dropImport, importOpen, importedKey, renderImport, wireImport } from "./import.js";
import { metaIsDirty, preparationView, renderPanel, reviewIsDirty, saveMeta, saveReview, setVerdict, showReviewStatus } from "./panel.js";
import { openModelDialog, refreshModel, renderModel, renderStability, stopStability } from "./quality.js";
import { refreshCaseList, renderRecent, showModelState, showStartMessage, wireStart } from "./start.js";
import * as V from "./viewer.js";

// ---- screens ---------------------------------------------------------------
const TITLE = { start: "start-title", import: "import-title", progress: "progress-title", failed: "failed-title", case: "case-title" };
let screen = null;

// Show one screen and move the focus to its heading, so keyboard and screen reader users land in the
// right place. Not on the very first screen: the browser's own starting point is right there.
function show(name) {
  const changed = screen !== name;
  for (const other of Object.keys(TITLE)) $(`view-${other}`).hidden = other !== name;
  // The case selector must not keep the focus either: it would swallow the shortcut keys.
  if ((changed && screen !== null) || document.activeElement === $("case-select")) $(TITLE[name]).focus({ preventScroll: true });
  if (changed) scrollTo(0, 0);
  screen = name;
  const c = ["start", "import"].includes(name) ? null : state.current;
  document.title = c ? `${caseLabel(c)} – NeuraScan` : name === "import" ? "Seri eşleştirme – NeuraScan" : "NeuraScan";
  $("sample-badge").hidden = !c?.sample;
}

// ---- asking before work is lost ----------------------------------------------
function ask({ title, text, ok, cancel }) {
  for (const open of document.querySelectorAll("dialog[open]")) open.close();   // never two dialogs at once
  const dialog = $("ask-dialog");
  $("ask-title").textContent = title;
  $("ask-text").textContent = text;
  $("ask-ok").textContent = ok;
  $("ask-cancel").textContent = cancel;
  dialog.returnValue = "cancel";                // what closing with Esc leaves behind
  dialog.showModal();
  return new Promise((resolve) => {
    dialog.addEventListener("close", () => resolve(dialog.returnValue === "ok"), { once: true });
  });
}

function unsavedWork() {
  if (screen === "import") return importOpen() ? ["açılan çekimin seri eşleştirmesi"] : [];
  if (screen !== "case" || !state.current) return [];
  return [
    reviewIsDirty() && "değerlendirme",
    V.hasUnsavedCorrection?.() && "maske düzeltmesi",
    metaIsDirty() && "çalışma bilgisi",
  ].filter(Boolean);
}

// ---- routing --------------------------------------------------------------------
let shownHash = null;             // the address that belongs to what is on screen
let leaving = false;              // the user agreed to drop unsaved work
let asking = false;

async function route() {
  if (asking) return history.replaceState(null, "", shownHash);
  const wanted = location.hash || "#/";
  if (wanted === shownHash) return undefined;
  const unsaved = leaving ? [] : unsavedWork();
  leaving = false;
  if (unsaved.length) {
    history.replaceState(null, "", shownHash);          // stay until the question is answered
    $("case-select").value = state.caseId ?? "";
    asking = true;
    const leave = await ask({
      title: "Kaydedilmemiş çalışma var",
      text: `Kaydedilmeyen: ${unsaved.join(", ")}. Çıkarsan kaybolur.`,
      ok: "Kaydetmeden çık", cancel: "Burada kal",
    });
    asking = false;
    if (leave) {
      dropImport();
      V.discardCorrection?.();                          // already answered; the viewer must not ask again
      leaving = true;
      location.hash = wanted;
    }
    return undefined;
  }
  shownHash = wanted;
  if (wanted === "#/yeni/eslestir") return importOpen() ? openImport() : backToStart("");
  const match = wanted.match(/^#\/vaka\/([a-z0-9-]+)$/);
  return match ? openCase(match[1]) : openStart(wanted === "#/yeni");
}

function newCase() {
  if (shownHash === "#/yeni") focusUpload();
  else location.hash = "#/yeni";
}

function focusUpload() {
  $("upload-title").focus({ preventScroll: true });
  $("dropzone").scrollIntoView({ block: "nearest" });
}

// Nothing of the previous case may keep running or stay visible.
function closeCase() {
  clearTimeout(state.pollTimer);
  stopStability();
  resetFollowup();
  state.caseId = null;
  state.current = null;
}

function openStart(atUpload = false, message = "") {
  closeCase();
  $("case-select").value = "";
  showStartMessage(message);
  renderRecent();
  show("start");
  if (atUpload) focusUpload();
  refreshCaseList().catch(() => {});
}

function openImport() {
  closeCase();
  $("case-select").value = "";
  renderImport();
  show("import");
}

function backToStart(message) {
  shownHash = "#/";
  history.replaceState(null, "", "#/");
  openStart(false, message);
}

// ---- opening a case ---------------------------------------------------------------
async function openCase(caseId) {
  closeCase();
  state.caseId = caseId;
  let current;
  try {
    current = await api(`/api/cases/${caseId}`);
  } catch (error) {
    if (state.caseId === caseId) backToStart(error.message);
    return;
  }
  if (state.caseId !== caseId) return;            // the user moved on while we waited
  state.current = current;
  await refreshCaseList().catch(() => {});        // the list feeds the comparison picker
  if (state.caseId !== caseId) return;

  if (current.status === "done") showCase(current);
  else if (current.status === "failed") showFailed(current);
  else showProgress(current);
}

// Ready: fill the panel and load the images.
async function showCase(current) {
  $("case-title").textContent = caseLabel(current);
  show("case");
  document.querySelector(".panel").scrollTop = 0;
  const missing = current.preparation?.missing ?? [];
  Object.assign(state, { sequence: SEQUENCES.find((s) => !missing.includes(s)) ?? "flair", view: "multi", visible: { 1: true, 2: true, 4: true }, maskOff: false });
  for (const box of $("layers").querySelectorAll("input")) box.checked = true;
  renderPanel(current);
  renderModel();
  renderStability();
  renderFollowup();
  V.syncControls();
  showOpacity();
  await V.viewer.load(current.id, state.sequence, { jumpTo: effectiveAnalysis(current).key_mm });
}

// The viewer saved (or undid) a mask correction: same case, new measurements.
async function caseUpdated(updated) {
  if (screen !== "case" || updated?.id !== state.caseId) return;
  state.current = updated;
  renderPanel(updated, { keepDraft: true });
  renderStability();
  await renderFollowup();
}

// ---- progress and failure ------------------------------------------------------------
const POLL_MS = 1000;
const retryKey = (id) => `neurascan-retry-${id}`;

function showProgress(current) {
  const caseId = current.id;
  // A retried case was uploaded long ago; then the clock starts at the retry.
  const retried = Number(sessionStorage.getItem(retryKey(caseId)));
  const since = retried || new Date(current.created_at).getTime();
  $("progress-name").textContent = caseLabel(current);
  $("progress-since").textContent = retried ? "Yeniden denemeden bu yana" : "Yüklemeden bu yana";
  $("progress-offline").hidden = true;
  let misses = 0, announced = "";
  let raw = sessionStorage.getItem(importedKey(caseId)) !== null;

  const draw = (c) => {
    $("progress-time").textContent = duration((Date.now() - since) / 1000);
    raw ||= isRawStage(c.progress?.stage) || Boolean(c.preparation);
    const steps = stageSteps(c.progress, raw);
    $("progress-steps").replaceChildren(...steps.map((s) =>
      el("li", { "data-state": s.state, ...(s.state === "now" ? { "aria-current": "step" } : {}) }, s.name, s.note && el("span", { className: "num" }, s.note))));
    const now = steps.find((s) => s.state === "now").name;
    if (now !== announced) $("progress-live").textContent = announced = now;     // spoken once per step
  };
  const poll = async () => {
    let latest = null;
    try {
      latest = await api(`/api/cases/${caseId}`);
      misses = 0;
    } catch (error) {
      if (state.caseId !== caseId) return;
      if (error.status === 404) return backToStart("Vaka silinmiş.");
      misses += 1;
    }
    if (state.caseId !== caseId) return;
    if (latest) state.current = latest;
    $("progress-offline").hidden = misses < 3;
    if (["done", "failed"].includes(latest?.status)) return openCase(caseId);
    draw(state.current);
    state.pollTimer = setTimeout(poll, POLL_MS);
  };
  draw(current);
  show("progress");
  state.pollTimer = setTimeout(poll, POLL_MS);
}

function showFailed(current) {
  $("failed-title").textContent = current.broken ? "Vaka kaydı bozuk" : "Analiz tamamlanamadı";
  $("failed-name").textContent = caseLabel(current);
  $("failed-message").textContent = current.error || "Neden kaydedilmedi.";
  const again = canRetry(current);
  $("retry-button").hidden = !again;
  $("failed-new").classList.toggle("btn-primary", !again);
  $("failed-hint").hidden = Boolean(current.broken);
  $("failed-hint").textContent = again ? "Yüklenen dosyalar duruyor; yeniden denemek için tekrar yüklemen gerekmez."
    : "Ham dosyalar silindi; yeniden denemek için çekimi baştan aç. Kendi dosyaların yerinde.";
  say("retry-error", "");
  const steps = current.preparation ? preparationView(current.preparation) : [];
  $("failed-steps").hidden = !steps.length;
  $("failed-steps-body").replaceChildren(...steps);
  show("failed");
}

async function retry(event) {
  const caseId = state.caseId;
  say("retry-error", "");
  try {
    await busy(event.currentTarget, () => api(`/api/cases/${caseId}/analyze`, { method: "POST" }));
    sessionStorage.setItem(retryKey(caseId), Date.now());
    if (state.caseId === caseId) openCase(caseId);
  } catch (error) {
    say("retry-error", error.message);
  }
}

// ---- report -----------------------------------------------------------------------------
async function openReport() {
  say("report-status", "");
  // The report is made from what is stored, so store the review first. If it cannot be stored, say so
  // instead of printing a report without the radiologist's note.
  if (reviewIsDirty() && !state.verdict) {
    say("report-status", "Notun henüz kaydedilmedi. Rapora girmesi için Uygun, Kısmen ya da Hatalı seç.");
    $("verdict-control").scrollIntoView({ block: "center" });
    $("verdict-control").querySelector("button").focus({ preventScroll: true });
    return;
  }
  if (V.hasUnsavedCorrection?.()) {
    const go = await ask({
      title: "Maske düzeltmesi kaydedilmedi",
      text: "Rapor, son kaydedilen maskenin ölçümleriyle oluşturulur.",
      ok: "Yine de oluştur", cancel: "Vazgeç",
    });
    if (!go) return;
  }
  // Open the tab first (inside the click) so pop-up blockers allow it, then point it at the PDF.
  const tab = window.open("", "_blank");
  if (reviewIsDirty() && !(await saveReview())) {
    tab?.close();
    say("report-status", "Değerlendirme kaydedilemediği için rapor oluşturulmadı.");
    return;
  }
  const other = comparedCaseId();
  const url = `/api/cases/${state.caseId}/report.pdf?t=${Date.now()}` + (other ? `&compare=${encodeURIComponent(other)}` : "");
  if (tab) tab.location = url;
  else say("report-status", "Tarayıcı yeni sekmeyi engelledi. Bu sayfa için açılır pencerelere izin ver.");
}

// ---- deleting a case ------------------------------------------------------------------------
function askDelete() {
  if (!state.current) return;
  for (const open of document.querySelectorAll("dialog[open]")) open.close();
  $("delete-name").textContent = caseLabel(state.current);
  say("delete-error", "");
  $("delete-dialog").showModal();
}

async function confirmDelete(event) {
  try {
    await busy(event.currentTarget, () => api(`/api/cases/${state.caseId}`, { method: "DELETE" }));
    V.discardCorrection?.();                            // drawn on a case that no longer exists; if deleting failed, it stays
    $("delete-dialog").close();
    backToStart("");
  } catch (error) {
    say("delete-error", error.message);
  }
}

// ---- keyboard shortcuts ------------------------------------------------------------------------
const VIEW_KEYS = { a: "axial", c: "coronal", s: "sagittal" };
const SLIDER_KEYS = ["ArrowUp", "ArrowDown", "ArrowLeft", "ArrowRight", "PageUp", "PageDown", "Home", "End"];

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
  if (isTyping(event.target)) return;
  const modified = event.ctrlKey || event.metaKey || event.altKey;
  if (event.key === "?" && !modified) { stop(event); return toggleHelp(); }
  // Viewer keys only when a finished case is on screen and no dialog is open.
  if ($("view-case").hidden || document.querySelector("dialog[open]")) return;
  if (event.target.type === "range" && SLIDER_KEYS.includes(event.key)) return;     // these move the slider itself
  if (V.viewerKey?.(event)) return stop(event);
  if (modified) return;
  const key = event.key.toLowerCase();
  if (["1", "2", "3", "4"].includes(key)) V.setSequence(SEQUENCES[Number(key) - 1]);
  else if (VIEW_KEYS[key]) V.setView(state.view === VIEW_KEYS[key] ? "multi" : VIEW_KEYS[key]);   // again: back to three
  else if (key === "m") V.toggleMask();
  else if (key === "g") V.jumpToLargest();
  else if (key === "h") toggleMap();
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

// ---- wiring --------------------------------------------------------------------------------------
function showOpacity() {
  const percent = Math.round(state.opacity * 100);
  $("opacity").value = percent;
  $("opacity-value").textContent = `%${percent}`;
}

function wireViewerControls() {
  $("sequence-control").addEventListener("click", (e) => V.setSequence(e.target.dataset.sequence));
  $("view-control").addEventListener("click", (e) => V.setView(e.target.dataset.view));
  $("jump-button").addEventListener("click", V.jumpToLargest);
  $("map-button").addEventListener("click", toggleMap);
  $("shortcut-button").addEventListener("click", toggleHelp);
  $("layers").addEventListener("change", (e) => {
    state.visible[Number(e.target.dataset.label)] = e.target.checked;
    V.viewer.applyLayers();
  });
  $("opacity").addEventListener("input", (e) => {
    state.opacity = Number(e.target.value) / 100;
    V.viewer.setOpacity(state.opacity);
    showOpacity();
  });
}

function wirePanel() {
  $("verdict-control").addEventListener("click", (e) => { if (e.target.dataset.verdict) setVerdict(e.target.dataset.verdict); });
  $("review-note").addEventListener("input", showReviewStatus);
  $("save-review").addEventListener("click", (e) => busy(e.currentTarget, saveReview));
  $("report-button").addEventListener("click", openReport);
  $("review-link").addEventListener("click", () => {
    $("review-title").scrollIntoView({ block: "center" });
    $("verdict-control").querySelector("button").focus({ preventScroll: true });
  });
  $("save-meta").addEventListener("click", async (e) => {
    if (!(await busy(e.currentTarget, saveMeta))) return;
    await refreshCaseList().catch(() => {});
    document.title = `${caseLabel(state.current)} – NeuraScan`;
    renderFollowup();                                     // the dates decide order and interval
  });
  for (const id of ["case-patient", "case-date"])
    $(id).addEventListener("input", () => { $("meta-status").textContent = metaIsDirty() ? "Kaydedilmedi." : ""; });
}

// With the mouse a case opens at once. With the keyboard a closed <select> changes on every arrow key, so there
// the choice only counts on Enter or when the focus leaves; Esc goes back to the open case.
function wireCaseSelect() {
  const select = $("case-select");
  let keyDown = false;              // a change while a key is held comes from that key
  const commit = () => { if (select.value && select.value !== state.caseId) location.hash = `#/vaka/${select.value}`; };
  select.addEventListener("keydown", (e) => {
    keyDown = !["Enter", "Tab", "Escape"].includes(e.key);
    if (e.key === "Escape") select.value = state.caseId ?? "";
    if (e.key !== "Enter" || !select.value || select.value === state.caseId) return;
    e.preventDefault();             // or the list would drop down
    commit();
  });
  select.addEventListener("keyup", () => { keyDown = false; });
  select.addEventListener("change", () => { if (!keyDown) commit(); });
  select.addEventListener("blur", () => {
    keyDown = false;
    if (document.activeElement !== select) commit();        // still active: only the window lost the focus
  });
}

function wire() {
  wireStart();
  wireImport();
  wireExports();
  wireFollowup();
  wireViewerControls();
  wirePanel();
  $("new-case").addEventListener("click", newCase);
  $("failed-new").addEventListener("click", newCase);
  wireCaseSelect();
  $("model-chip").addEventListener("click", () => {
    if (screen !== "case") return openModelDialog();
    $("model-title").focus({ preventScroll: true });
    $("model-block").scrollIntoView({ block: "start" });
  });
  $("retry-button").addEventListener("click", retry);
  for (const button of document.querySelectorAll('[data-action="delete-case"]')) button.addEventListener("click", askDelete);
  $("delete-confirm").addEventListener("click", confirmDelete);

  document.addEventListener("neurascan:case-updated", (e) => caseUpdated(e.detail));
  window.addEventListener("keydown", onKey, true);    // true = capture phase, before NiiVue
  window.addEventListener("hashchange", route);
  window.addEventListener("beforeunload", (e) => { if (unsavedWork().length) e.preventDefault(); });
}

async function start() {
  wire();
  try {
    showModelState(await refreshModel());
    await refreshCaseList();
  } catch (error) {
    shownHash = location.hash || "#/";
    show("start");
    return showStartMessage(error.message);
  }
  return route();
}

// Handy when debugging from the browser console.
window.neurascan = { state, viewer: V.viewer };

start();
