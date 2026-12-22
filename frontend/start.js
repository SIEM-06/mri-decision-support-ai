// The start screen: sample patient, upload form, stored cases.

import { $, SEQUENCES, SEQUENCE_LABEL, api, busy, el, say, state } from "./common.js";
import { caseLabel, dateTimeTr, dateTr, sequenceFromName } from "./format.js";

const RECENT = 6;           // how many stored cases are listed before "show all"
let showAll = false;

export const showUploadError = (message) => say("upload-error", message);

// The real public scan. The server answers with the newest study of the sample, which is the artificial follow-up;
// what people see first must be the real one. Both ids are fixed in backend/sample.py.
const REAL_SAMPLE = "ornek-1";

// Opening a case only changes the address; app.js listens to that and does the rest.
const goTo = (id) => { location.hash = `#/vaka/${id}`; };

// ---- stored cases ----------------------------------------------------------
const STATUS = { queued: "Sırada", running: "Çalışıyor", failed: "Başarısız" };

export function renderRecent() {
  const { cases } = state;
  $("recent-empty").hidden = cases.length > 0;
  $("recent-list").replaceChildren(...cases.slice(0, showAll ? undefined : RECENT).map((c) =>
    el("li", {}, el("a", { href: `#/vaka/${c.id}` },
      el("span", { className: c.sample ? "recent-name is-wide" : "recent-name" }, c.sample ? el("strong", { className: "tag" }, "ÖRNEK") : null,
        el("span", {}, c.sample ? c.name.replace(/^ÖRNEK · /, "") : c.name)),
      c.sample ? null : el("span", { className: "recent-patient" }, c.patient ?? ""),
      el("span", { className: "recent-date num" }, c.study_date ? dateTr(c.study_date) : ""),
      el("span", { className: "recent-status", "data-status": c.status }, STATUS[c.status] ?? `Yükleme ${dateTimeTr(c.created_at)}`),
    ))));
  $("recent-all").hidden = showAll || cases.length <= RECENT;
  $("recent-all").textContent = `Tümünü göster (${cases.length})`;
}

export async function refreshCaseList() {
  const cases = (state.cases = await api("/api/cases"));
  $("case-select").replaceChildren(
    new Option(cases.length ? "Vaka seç" : "Kayıtlı vaka yok", ""),
    ...cases.map((c) => new Option(caseLabel(c) + (STATUS[c.status] ? ` · ${STATUS[c.status].toLowerCase()}` : ""), c.id)));
  $("case-select").value = state.caseId ?? "";
  renderRecent();
}

// ---- upload form -----------------------------------------------------------
function renderSlots() {
  $("slots").replaceChildren(...SEQUENCES.map((sequence) => {
    const file = state.files[sequence];
    const label = SEQUENCE_LABEL[sequence];
    const input = el("input", { type: "file", accept: ".nii,.gz", hidden: true });
    input.addEventListener("change", () => {
      if (!input.files[0]) return;
      state.files[sequence] = input.files[0];
      renderSlots();
      $("slots").children[SEQUENCES.indexOf(sequence)].querySelector("button").focus();
    });
    const pick = el("button", { className: "slot-pick", type: "button", "aria-label": `${label} dosyası ${file ? "değiştir" : "seç"}` },
      file ? "Değiştir" : "Seç");
    pick.addEventListener("click", () => input.click());
    return el("li", { className: file ? "is-filled" : "" },
      el("span", { className: "slot-name" }, label),
      el("span", { className: "slot-file", title: file?.name ?? "" }, file ? file.name : "Dosya seçilmedi"), pick, input);
  }));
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
  showUploadError(unmatched.length ? `Sekansı adından anlaşılamayan dosya: ${unmatched.join(", ")}. Aşağıdan elle seç.` : "");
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

  const button = $("upload-button");
  showUploadError("");
  button.textContent = "Dosyalar denetleniyor";
  try {
    const created = await busy(button, () => api("/api/cases", { method: "POST", body }));
    if (!created) return undefined;
    state.files = {};
    $("upload-form").reset();
    renderSlots();
    goTo(created.id);
  } catch (error) {
    showUploadError(error.message);
  } finally {
    button.textContent = "Analiz et";
  }
  return undefined;
}

async function openPrepared(path, button, errorId, id = null) {
  say(errorId, "");
  try {
    const opened = await busy(button, () => api(path, { method: "POST" }));
    if (opened) goTo(id ?? opened.id);
  } catch (error) {
    say(errorId, error.message);
  }
}

// Without a model file nothing can be analysed. Said before the user picks four files, not after.
export function showModelState(model) {
  say("model-missing", model.available ? "" :
    "Model dosyası bulunamadı; yeni çekim analiz edilemez. best_model.pt dosyasını models/ klasörüne koyup sayfayı yenile. Örnek hasta modelsiz de açılır.");
  $("upload-button").disabled = !model.available;
  $("demo-button").hidden = !(model.available && model.demo_case_available);
}

export function wireStart() {
  $("sample-button").addEventListener("click", (e) => openPrepared("/api/cases/sample", e.currentTarget, "sample-error", REAL_SAMPLE));
  $("demo-button").addEventListener("click", (e) => openPrepared("/api/cases/demo", e.currentTarget, "upload-error"));
  $("upload-form").addEventListener("submit", submitUpload);
  $("recent-all").addEventListener("click", () => {
    showAll = true;
    renderRecent();
    $("recent-list").children[RECENT]?.querySelector("a").focus();
  });

  const dropzone = $("dropzone"), multi = $("multi-input");
  dropzone.addEventListener("click", () => multi.click());
  dropzone.addEventListener("keydown", (e) => {
    if (e.key === "Enter" || e.key === " ") { e.preventDefault(); multi.click(); }
  });
  multi.addEventListener("change", () => { assignFiles(multi.files); multi.value = ""; });
  for (const type of ["dragenter", "dragover"])
    dropzone.addEventListener(type, (e) => { e.preventDefault(); dropzone.classList.add("is-over"); });
  for (const type of ["dragleave", "drop"])
    dropzone.addEventListener(type, (e) => { e.preventDefault(); dropzone.classList.remove("is-over"); });
  dropzone.addEventListener("drop", (e) => assignFiles(e.dataTransfer.files));
  // Dropping a file outside the zone must not make the browser navigate away to it.
  for (const type of ["dragover", "drop"]) window.addEventListener(type, (e) => e.preventDefault());
  renderSlots();
}
