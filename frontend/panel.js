// The right-hand panel: findings, measurements, warnings, the radiologist's review, study info.
// Follow-up lives in followup.js, model quality and stability in quality.js.

import { $, LAYERS, SEQUENCE_LABEL, el, say, sendJson, state } from "./common.js";
import {
  REGIONS, REGION_NAME, VERDICT_NAME, dateTimeTr, duration, effectiveAnalysis, effectiveSummary, enhancingDiameter, inputWarnings, isCorrected,
  middleOf, midlineText, number, numberOr, preparationRows, reviewDirty, sideText, sizeText, sliceText, speckText, splitNote, volumeText,
} from "./format.js";
import { viewer } from "./viewer.js";

// ``keepDraft``: the same case was measured again (mask correction); do not wipe what is being typed.
export function renderPanel(current, { keepDraft = false } = {}) {
  const analysis = effectiveAnalysis(current);
  $("demo-banner").hidden = !current.model?.is_demo;
  renderSampleNote(current);
  // What went less than well while preparing counts for the result too; the details are in "Hazırlık".
  renderWarnings(inputWarnings(current, SEQUENCE_LABEL));
  $("summary").textContent = effectiveSummary(current);
  $("no-tumor-note").hidden = analysis.has_tumor;
  $("jump-button").hidden = !analysis.has_tumor;
  renderMeasurements(current, analysis);
  renderReview(current, keepDraft);
  renderStudy(current, keepDraft);
  renderPreparation(current.preparation);
  if (!keepDraft) say("report-status", "");
}

function renderSampleNote(current) {
  $("sample-note").hidden = !current.sample;
  const [first, rest] = splitNote(current.sample_note);
  $("sample-note-first").textContent = first || "Açık veriden örnek; gerçek bir hasta kaydı değildir.";
  $("sample-note-more").hidden = !rest;
  $("sample-note-more").open = false;
  $("sample-note-rest").textContent = rest;
  // The sample is two studies. Offer the other one by its full name, which says whether it is real or made.
  const other = current.sample && state.cases.find((c) => c.sample && c.id !== current.id && c.status === "done");
  $("sample-other").hidden = !other;
  if (!other) return;
  $("sample-other").href = `#/vaka/${other.id}`;
  $("sample-other").textContent = `Diğer çekimi aç: ${other.name.replace(/^ÖRNEK · /, "")}`;
}

// ---- input warnings (backend/quality.py) --------------------------------------
const WARNING_TOPIC = {
  spacing: "voksel boyutu", shape: "hacim boyutu", orientation: "yönelim",
  affine_mismatch: "hizalama", registration_failed: "hizalama", thick_slices: "kalın kesit", partial_coverage: "eksik kapsama",
  missing_slices: "eksik kesit", number_gaps: "eksik kesit", partial_volume: "eksik kesit", dates_differ: "farklı tarihler", empty: "boş sekans", constant: "düz sekans", missing_sequence: "eksik sekans",
};

// "strong" = the result is probably wrong: always open. The rest folds into one line.
function renderWarnings(warnings) {
  const strong = warnings.filter((w) => w.level === "strong");
  const mild = warnings.filter((w) => w.level !== "strong");
  $("warnings").hidden = !warnings.length;
  $("strong-warnings").hidden = !strong.length;
  $("strong-warnings").replaceChildren(...strong.map((w) => el("li", {}, el("strong", {}, "Sonuç yanlış olabilir. "), w.message)));
  $("warning-details").hidden = !mild.length;
  $("warning-details").open = false;
  const topics = [...new Set(mild.map((w) => WARNING_TOPIC[w.code] ?? "girdi"))];
  $("warning-summary").textContent = `${mild.length === 1 ? "Girdi uyarısı" : `${mild.length} girdi uyarısı`}: ${topics.join(", ")}`;
  $("warning-list").replaceChildren(...mild.map((w) => el("li", {}, w.message)));
}

// ---- preparation of a hospital scan (src/prep) ------------------------------------
// The lowest edge agreement that src/prep/register.py accepts.
const MIN_FIT = 0.25;

function renderPreparation(preparation) {
  $("preparation").hidden = !preparation;
  $("preparation-source").textContent = { dicom: "ham DICOM'dan", nifti: "NIfTI'den" }[preparation?.source] ?? "";
  if (preparation) $("preparation-body").replaceChildren(...preparationView(preparation));
}

// Steps, how well the sequences lie on each other, warnings. Also shown when the preparation is what failed.
export function preparationView(preparation) {
  const { steps = [], warnings = [], missing = [] } = preparation;
  const rows = preparationRows(preparation, SEQUENCE_LABEL);
  const fits = rows.some((r) => /\d/.test(r.fit));
  return [
    missing.length ? el("p", {}, `${missing.map((r) => SEQUENCE_LABEL[r] ?? r).join(", ")} olmadan analiz edildi.`) : null,
    warnings.length ? el("ul", { className: "cautions" }, ...warnings.map((w) => el("li", {}, w.message))) : null,
    rows.length ? el("table", { className: "table" },
      el("thead", {}, el("tr", {}, ...["Sekans", "Kesit", "En kalın", "Uyum"].map((t) => el("th", { scope: "col" }, t)))),
      el("tbody", {}, ...rows.map((r) => el("tr", {}, el("th", { scope: "row" }, r.name),
        ...[r.slices, r.voxel].map((t) => el("td", {}, t)), el("td", { className: /\d|–/.test(r.fit) ? "" : "words" }, r.fit))))) : null,
    fits ? el("p", { className: "fine" }, `Uyum: sekansın kenarlarının referansla örtüşmesi, 1 tam örtüşme. ${number(MIN_FIT, 2)}'in altı kabul edilmez. Doğruluk yüzdesi değildir.`) : null,
    steps.length ? el("details", {}, el("summary", {}, `Yapılan işlemler (${steps.length})`),
      el("ol", { className: "prep-steps" }, ...steps.map((s) => el("li", { "data-state": s.ok === false ? "failed" : "done" }, el("span", {}, s.message),
        Number.isFinite(s.seconds) ? el("span", { className: "num fine" }, duration(s.seconds)) : null)))) : null,
  ].filter(Boolean);
}

// ---- measurements ----------------------------------------------------------------
function jumpButton(text, label, mm) {
  const button = el("button", { type: "button", className: "jump", title: "Bu kesite git", "aria-label": label }, text);
  button.addEventListener("click", () => viewer.jump(mm));
  return button;
}

function fact(name, qualifier, value, note = "") {
  return el("div", {}, el("dt", {}, name, qualifier && el("em", {}, ` ${qualifier}`)),
    el("dd", {}, ...[value].flat(), note && el("small", {}, note)));
}

// "57 × 37 mm" with a button to the slice it was measured on (when that place is known).
function diameterValue(d, mm) {
  const size = el("span", { className: "num" }, sizeText(d));
  if (!d) return [size];
  const slice = `kesit ${sliceText(d)}`;
  return [size, mm ? jumpButton(slice, `Aksiyel ${slice}, bu kesite git`, mm) : el("span", { className: "slice num" }, slice)];
}

function renderMeasurements(current, analysis) {
  const v = analysis.volumes_cm3;
  for (const region of REGIONS) $(`vol-${region.toLowerCase()}`).textContent = volumeText(v[region]);
  $("measure-source").textContent = isCorrected(current) ? "elle düzeltme" : "model çizimi";
  renderComposition(v);

  $("facts").hidden = !analysis.has_tumor;
  if (analysis.has_tumor) {
    const et = enhancingDiameter(analysis);
    $("facts").replaceChildren(
      fact("Tüm tümör çapı", "ödem dahil", diameterValue(analysis.diameters_mm, middleOf(analysis.diameters_mm) ?? analysis.key_mm)),
      fact("Kontrast tutan çap", "uzun × dik", et.d ? diameterValue(et.d, middleOf(et.d)) : et.text, et.note),
      fact("Taraf", "yaklaşık", sideText(analysis)),
      fact("Orta hat", "yaklaşık", midlineText(analysis)),
    );
  }
  say("fact-note", analysis.et_diameters_mm ? "Çaplar RANO değerlendirmesi değildir." : "");
  renderFoci(analysis.lesions ?? []);
  say("specks", speckText(analysis.specks));
  renderCorrection(current);
}

// Composition of the whole tumour: edema = WT - TC, necrotic core = TC - ET, enhancing = ET.
function renderComposition(v) {
  const parts = [v.WT - v.TC, v.TC - v.ET, v.ET].map((value, i) => ({ layer: LAYERS[i], share: v.WT > 0 ? Math.max(0, value) / v.WT : 0 }));
  const text = parts.map((p) => `${p.layer.name} %${number(p.share * 100, 0)}`).join(", ");
  const bar = $("composition");
  bar.hidden = !(v.WT > 0);
  bar.title = text;
  bar.setAttribute("aria-label", `Tümör bileşimi: ${text}`);
  bar.replaceChildren(...parts.filter((p) => p.share > 0).map((p) => {
    const segment = el("span");
    segment.style.flexGrow = p.share;
    segment.style.background = `rgb(${p.layer.rgb.join(",")})`;
    return segment;
  }));
}

function renderFoci(lesions) {
  $("foci").hidden = lesions.length < 2;
  $("foci-title").textContent = `${lesions.length} odak`;
  $("foci-list").replaceChildren(...lesions.map((f) => {
    const side = { left: "Sol", right: "Sağ" }[f.side] ?? "Orta hat";
    const button = el("button", { type: "button", title: "Bu odağa git" },
      el("span", { className: "num" }, String(f.index)), el("span", {}, side),
      el("span", { className: "num" }, `${volumeText(f.volumes_cm3.WT)} cm³`), el("span", { className: "num" }, sizeText(f.diameters_mm)));
    button.addEventListener("click", () => viewer.jump(f.key_mm));
    return el("li", {}, button);
  }));
}

function renderCorrection(current) {
  const shown = isCorrected(current);
  $("corrected").hidden = !shown;
  $("volumes").hidden = shown;                    // the table has the same three numbers, next to the model's
  if (!shown) return;
  const c = current.correction;
  $("corrected-rows").replaceChildren(...REGIONS.map((r) => el("tr", {},
    el("th", { scope: "row" }, REGION_NAME[r]),
    el("td", {}, volumeText(current.analysis.volumes_cm3[r])),
    el("td", { className: "is-current" }, volumeText(c.analysis.volumes_cm3[r])),
    el("td", {}, numberOr(c.dice_vs_model?.[r], 2)))));
  $("corrected-note").textContent =
    `Geçerli olan: düzeltilmiş ölçüm (${c.revision ? `${c.revision}. düzeltme, ` : ""}${dateTimeTr(c.saved_at)}). ` +
    `Değişen hacim ${volumeText(c.changed_cm3)} cm³. Dice: düzeltmenin modelle örtüşmesi, 1 tam örtüşme.`;
}

// ---- review --------------------------------------------------------------------------
const revisionOf = (current) => current.correction?.revision ?? 0;
const maskName = (revision) => (revision ? `${revision}. düzeltme` : "model çizimi");

function pressVerdict() {
  for (const button of $("verdict-control").querySelectorAll("button"))
    button.setAttribute("aria-pressed", String(button.dataset.verdict === state.verdict));
}

export function setVerdict(verdict) {
  state.verdict = verdict;
  pressVerdict();
  showReviewStatus();
}

export function showReviewStatus() {
  const { review } = state.current;
  const status = $("review-status");
  status.dataset.tone = "";
  // Repeated beside the report button: with a long panel the review itself may be out of sight.
  $("review-link").textContent = `Değerlendirme: ${reviewIsDirty() ? "kaydedilmedi" : review ? VERDICT_NAME[review.verdict] : "henüz yok"}`;
  if (!reviewIsDirty()) {
    status.textContent = review ? `Kaydedildi: ${VERDICT_NAME[review.verdict]}, ${dateTimeTr(review.saved_at)}` : "Henüz değerlendirilmedi.";
    return;
  }
  status.dataset.tone = "warn";
  status.textContent = state.verdict ? "Kaydedilmedi." : "Not kaydedilmedi. Kaydetmek için önce Uygun, Kısmen ya da Hatalı seç.";
}

export const reviewIsDirty = () => reviewDirty(state.current?.review, state.verdict, $("review-note").value);

function renderReview(current, keepDraft) {
  if (!keepDraft) {
    state.verdict = current.review?.verdict ?? null;
    $("review-note").value = current.review?.note ?? "";
    $("review-history").open = false;
  }
  pressVerdict();
  showReviewStatus();

  // A verdict belongs to the mask it was given for. After a new correction it needs a fresh look.
  const judged = current.review?.correction_revision ?? 0;
  say("review-outdated", current.review && judged !== revisionOf(current)
    ? `Kayıtlı değerlendirme önceki maske için verildi (${maskName(judged)}). Şimdiki maskeyi yeniden değerlendir.` : "");

  const older = [...(current.reviews ?? [])].reverse();
  $("review-history").hidden = !older.length;
  $("review-history-title").textContent = `Önceki değerlendirmeler (${older.length})`;
  $("review-history-list").replaceChildren(...older.map((r) => el("li", {},
    el("p", {}, el("strong", {}, VERDICT_NAME[r.verdict] ?? r.verdict), " ",
      el("span", { className: "fine" }, `${dateTimeTr(r.saved_at)}, ${maskName(r.correction_revision ?? 0)}`)),
    r.note && el("p", {}, r.note))));
}

// true when the review is safely stored.
export async function saveReview() {
  if (!state.verdict) {
    $("review-status").dataset.tone = "warn";
    $("review-status").textContent = "Önce Uygun, Kısmen ya da Hatalı seç.";
    $("verdict-control").querySelector("button").focus();
    return false;
  }
  const caseId = state.caseId;
  try {
    const saved = await sendJson(`/api/cases/${caseId}/review`, "PUT", { verdict: state.verdict, note: $("review-note").value });
    if (state.caseId !== caseId) return true;
    state.current = saved;
    renderReview(saved, true);
    return true;
  } catch (error) {
    $("review-status").dataset.tone = "warn";
    $("review-status").textContent = `Kaydedilemedi. ${error.message}`;
    return false;
  }
}

// ---- study info --------------------------------------------------------------------------
function renderStudy(current, keepDraft) {
  if (!keepDraft) {
    $("case-patient").value = current.patient ?? "";
    $("case-date").value = current.study_date ?? "";
    $("meta-status").textContent = "";
  }
  const p = current.provenance;
  const rows = [["Yüklenme", dateTimeTr(current.created_at)], ["Analiz", dateTimeTr(current.finished_at)]];
  if (p) {
    rows.push(["Model özeti (SHA-256)", p.model_sha256?.slice(0, 12)], ["Program sürümü", p.app_version],
      ["Hesaplama", p.device === "cpu" ? "işlemci" : p.device && `ekran kartı (${p.device})`]);
  }
  $("provenance").replaceChildren(...rows.filter(([, value]) => value).map(([name, value]) =>
    fact(name, "", el("span", { className: "num" }, value))));
}

export const metaIsDirty = () => Boolean(state.current) && ($("case-patient").value.trim() !== (state.current.patient ?? "")
  || $("case-date").value !== (state.current.study_date ?? ""));

export async function saveMeta() {
  const caseId = state.caseId;
  try {
    const saved = await sendJson(`/api/cases/${caseId}`, "PATCH", { patient: $("case-patient").value, study_date: $("case-date").value });
    if (state.caseId !== caseId) return false;
    state.current = saved;
    $("meta-status").textContent = "Kaydedildi.";
    return true;
  } catch (error) {
    $("meta-status").textContent = `Kaydedilemedi. ${error.message}`;
    return false;
  }
}
