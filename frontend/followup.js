// Follow-up: comparing two studies, opening them side by side, and all studies of a patient over time.
// The comparison is about measurements; where something changed is shown by the change map (change.js).
// Nothing here names a response category or predicts anything.

import { $, api, el, state } from "./common.js";
import {
  REGIONS, REGION_NAME, caseLabel, cautionTexts, compareCandidates, dateTr, isArtificial, orderPair, percentText, sameModel, signed, sizeText, volumeText,
} from "./format.js";
import { hideTooltip, timelineChart } from "./charts.js";
import { hideChange, showChange } from "./change.js";
import * as V from "./viewer.js";

let timeline = null;                // the last /api/timeline answer, kept to redraw on resize

let dismissed = false;              // the user closed the comparison of this case: do not open it again by itself
let request = 0;                    // number of the latest comparison asked for; an older answer is ignored

// Everything for a case that was just opened, measured again, or given another date or patient label.
export async function renderFollowup() {
  const open = otherCase()?.id;                   // before the list below is rebuilt
  const { earlier } = fillCompareOptions();
  await Promise.all([
    renderTimeline(),
    // The question is nearly always "what changed since last time?", so that comparison is ready at once.
    open ? runCompare(open) : earlier && !dismissed ? runCompare() : null,
  ]);
}

export function resetFollowup() {
  dismissed = false;
  closeCompare();
  $("compare-select").replaceChildren();          // a new case starts with the default pick
  $("compare-in-report").checked = true;
  $("timeline").hidden = true;
  timeline = null;
  hideTooltip();
  V.closeSideBySide?.();
}

// ---- comparison ------------------------------------------------------------------
function fillCompareOptions() {
  const select = $("compare-select");
  const previous = select.value;                  // keep the user's pick when the list is rebuilt
  const { samePatient, rest, earlier } = compareCandidates(state.cases, state.current);
  const groups = [[`Aynı hasta (${state.current.patient})`, samePatient], ["Diğer vakalar", rest]];
  select.replaceChildren(...groups.filter(([, items]) => items.length).map(([label, items]) =>
    el("optgroup", { label }, ...items.map((c) => new Option(caseLabel(c), c.id)))));
  const all = [...samePatient, ...rest];
  const pick = all.find((c) => c.id === previous) ?? earlier ?? samePatient[0];
  if (!pick) select.prepend(new Option("Çalışma seç", ""));      // never suggest another person's scan
  select.value = pick?.id ?? "";
  document.querySelector(".compare-pick").hidden = !all.length;
  if (!all.length) $("compare-status").textContent = "Karşılaştırmak için analizi tamamlanmış ikinci bir vaka gerekir.";
  return { earlier };
}

async function runCompare(otherId = $("compare-select").value) {
  const mine = ++request;
  const other = state.cases.find((c) => c.id === otherId);
  if (!other) {
    $("compare-status").textContent = "Önce bir çalışma seç.";
    return;
  }
  const [earlier, later] = orderPair(state.current, other);
  $("compare-status").textContent = "Karşılaştırılıyor";
  try {
    const result = await api(`/api/compare?a=${encodeURIComponent(earlier.id)}&b=${encodeURIComponent(later.id)}`);
    if (mine !== request) return;                   // closed, asked again, or another case is open by now
    state.compare = result;
    renderCompare(result);
    $("compare-status").textContent = "";
  } catch (error) {
    if (mine !== request) return;
    closeCompare();
    $("compare-status").textContent = error.message;
  }
}

function renderCompare(result) {
  const { earlier, later, days } = result;
  const when = (c) => (c.study_date ? dateTr(c.study_date) : `${c.name} (tarih yok)`);
  $("artificial-note").hidden = !state.cases.some((c) => [earlier.id, later.id].includes(c.id) && isArtificial(c));
  $("compare-heading").textContent = `${when(earlier)} → ${when(later)}${days !== null ? ` · ${days} gün` : ""}`;

  const row = (name, ...cells) => el("tr", {}, el("th", { scope: "row" }, name), ...cells.map((c) => el("td", {}, c)));
  const rows = REGIONS.map((r) => {
    const v = result.volumes_cm3[r];
    return row(REGION_NAME[r], volumeText(v.before), volumeText(v.after), signed(v.change), percentText(v));
  });
  const d = result.diameters_mm;
  if (d.before || d.after) {
    // Diameters are given as long × short; the difference is that of the long one.
    const short = (x) => (x ? sizeText(x).replace(" mm", "").replaceAll(" ", "\u200a") : "–");
    rows.push(row("Çap, mm", short(d.before), short(d.after), d.change ? signed(d.change.long, 0) : "–", ""));
  }
  $("compare-rows").replaceChildren(...rows);

  const cautions = cautionTexts(result);
  $("compare-cautions").hidden = !cautions.length;
  $("compare-cautions").replaceChildren(...cautions.map((text) => el("li", {}, text)));

  $("compare-note").textContent = result.note ?? "";
  const notes = [];
  if (d.before && d.after && !d.change) notes.push("Çaplar farklı kurallarla ölçüldüğü için farkı verilmedi.");
  // null = unknown, which is not the same as different (that one arrives as a caution).
  if (result.same_model === null && [earlier, later].some((c) => c.source !== "corrected"))
    notes.push("Eski vakada model kaydı yok; iki çalışmanın aynı modelle analiz edilip edilmediği bilinmiyor.");
  $("compare-remark").textContent = notes.join(" ");
  $("compare-result").hidden = false;
  showChange(earlier.id, later.id);
  showReportPlan();
}

function closeCompare() {
  request += 1;                    // an answer still on its way must not open it again
  state.compare = null;
  $("compare-result").hidden = $("artificial-note").hidden = true;
  hideChange();
  $("compare-status").textContent = "";
  V.closeSideBySide?.();
  showReportPlan();
}

async function openSideBySide() {
  const caseId = state.caseId;
  try {
    // Fetched again: the viewer needs whole cases, and a correction may have been saved since.
    const [earlier, later] = await Promise.all([state.compare.earlier, state.compare.later].map((c) => api(`/api/cases/${c.id}`)));
    if (state.caseId !== caseId) return;
    await V.openSideBySide(earlier, later);
    // On a narrow window the pictures are above the panel, out of sight.
    document.querySelector(".viewer").scrollIntoView({ block: "nearest" });
  } catch (error) {
    $("compare-status").textContent = error.message;
  }
}

// The study the open case is compared with, or null.
const otherCase = () => (state.compare ? [state.compare.earlier, state.compare.later].find((c) => c.id !== state.caseId) : null);

export const comparedCaseId = () => ($("compare-in-report").checked ? otherCase()?.id ?? null : null);

// Said next to the PDF button, so nobody is surprised by what is (not) in the report. Empty: no comparison.
function showReportPlan() {
  const other = comparedCaseId() && otherCase();
  $("report-plan").textContent = other ? `Karşılaştırma: ${other.study_date ? dateTr(other.study_date) : other.name}` : "";
}

// ---- timeline -----------------------------------------------------------------------
async function renderTimeline() {
  const { patient } = state.current;
  const caseId = state.caseId;
  timeline = null;
  if (patient) {
    const answer = await api(`/api/timeline?patient=${encodeURIComponent(patient)}`).catch(() => null);
    if (state.caseId !== caseId) return;
    timeline = answer;
  }
  drawTimeline();
}

export function drawTimeline() {
  const studies = timeline?.studies ?? [];
  $("timeline").hidden = studies.length < 2;
  if (studies.length < 2) return;
  hideTooltip();
  $("timeline-chart").replaceChildren(timelineChart(studies, state.caseId, $("timeline-chart").clientWidth));

  const pairs = studies.slice(1).map((s, i) => sameModel(studies[i], s));
  const key = (sign, text) => el("li", {}, el("span", { className: "sign", "aria-hidden": "true" }, sign), text);
  $("timeline-legend").replaceChildren(...[
    key("●", "Model çizimi"),
    studies.some((s) => s.source === "corrected") && key("◆", "Radyolog düzeltmesi"),
    studies.some((s) => s.warnings?.length) && key("△", "Girdi uyarısı var"),
    pairs.includes(false) && key("┊", "Model değişti"),
  ].filter(Boolean));

  const undated = timeline.undated ?? [];
  $("timeline-note").textContent = [
    "Birim cm³. Her bölgenin ölçeği ayrıdır ve sıfırdan başlar. Çizgi yalnızca ölçümleri bağlar; tahmin değildir.",
    ...studies.filter((s) => state.cases.some((c) => c.id === s.id && isArtificial(c)))
      .map((s) => `${dateTr(s.study_date)} noktası gerçek değildir: bilgisayarla üretilmiş yapay çekim.`),
    pairs.includes(null) && "Eski vakalarda model kaydı yok; model değişmiş olabilir.",
    undated.length && `Tarihi girilmediği için grafikte yok: ${undated.map((u) => u.name).join(", ")}.`,
  ].filter(Boolean).join(" ");

  const remarks = (s, i) => [
    s.source === "corrected" ? "düzeltilmiş" : "model",
    i > 0 && pairs[i - 1] === false && "model değişti",
    s.warnings?.length && "girdi uyarısı",
  ].filter(Boolean).join(", ");
  $("timeline-table").replaceChildren(
    el("thead", {}, el("tr", {}, ...["Tarih", "Tüm", "Çekirdek", "Kontrast", "Not"].map((t) => el("th", { scope: "col" }, t)))),
    el("tbody", {}, ...studies.map((s, i) => el("tr", {},
      el("th", { scope: "row" }, s.id === state.caseId ? el("strong", {}, dateTr(s.study_date)) : el("a", { href: `#/vaka/${s.id}` }, dateTr(s.study_date))),
      ...REGIONS.map((r) => el("td", {}, volumeText(s.volumes_cm3[r]))),
      el("td", { className: "words" }, remarks(s, i))))));
}

export function wireFollowup() {
  $("compare-button").addEventListener("click", () => runCompare());
  $("compare-close").addEventListener("click", () => {
    dismissed = true;
    closeCompare();
    $("compare-button").focus();
  });
  $("compare-in-report").addEventListener("change", showReportPlan);
  $("side-by-side-button").addEventListener("click", openSideBySide);
  let width = 0;                    // redraw only when the width really changed, or this would loop
  new ResizeObserver(([entry]) => {
    if (Math.round(entry.contentRect.width) === width) return;
    width = Math.round(entry.contentRect.width);
    if (width && timeline) drawTimeline();
  }).observe($("timeline-chart"));
}
