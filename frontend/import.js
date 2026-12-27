// Opening a scan as it comes from the hospital: pick or drop, send, then say which series is which sequence.
// Nothing becomes a case before the user has confirmed that. Until then the files lie in a temporary folder of the
// server, which is emptied as soon as the user confirms, gives up or leaves.

import { $, SEQUENCES, SEQUENCE_LABEL, api, busy, el, say, sendFiles, sendJson, state } from "./common.js";
import { dateTr } from "./format.js";
import { assign, guessedRoles, isoDate, mappingState, megabytes, pathOf, repeatedNames, scanFiles, seriesFacts, sizeOf, usable } from "./import-core.js";

// What to look for, so that a wrong guess is noticed.
const LOOKS = {
  flair: "Beyin suyu koyu, ödem parlak",
  t1: "Beyin suyu koyu, beyaz madde açık gri",
  t1ce: "T1 gibi; damarlar ve tutan bölgeler parlak",
  t2: "Beyin suyu parlak",
};

let current = null;             // { id, studies, expires_at } from the server
let study = null;               // the one being mapped
let roles = {};                 // sequence -> series key or null
let sending = null;             // AbortController while files are on their way

export const importOpen = () => Boolean(current);
export const importedKey = (caseId) => `neurascan-imported-${caseId}`;

// ---- picking files ---------------------------------------------------------------
// Everything that was dropped, folders included. The entries must be asked for before the first await.
export async function droppedFiles(transfer) {
  const entries = [...transfer.items].map((item) => item.webkitGetAsEntry?.()).filter(Boolean);
  if (!entries.length) return [...transfer.files];
  const files = [];
  const visit = async (entry) => {
    if (entry.isFile) {
      const file = await new Promise((resolve, reject) => { entry.file(resolve, reject); });
      file.droppedPath = entry.fullPath.replace(/^\//, "");
      return files.push(file);
    }
    const reader = entry.createReader();
    for (;;) {                                     // the browser hands out at most 100 names at a time
      const some = await new Promise((resolve, reject) => { reader.readEntries(resolve, reject); });
      if (!some.length) return undefined;
      for (const child of some) await visit(child);
    }
  };
  for (const entry of entries) await visit(entry);
  return files;
}

// ---- sending --------------------------------------------------------------------------
export async function sendScan(all) {
  if (sending) return;
  const { files, skipped } = scanFiles(all);
  say("import-error", "");
  if (!files.length) {
    say("import-error", all.length ? "Seçilenler arasında MR dosyası yok. DICOM klasörünü, ZIP dosyasını ya da NIfTI dosyalarını seç." : "Klasör boş görünüyor.");
    return;
  }
  const repeated = repeatedNames(files);
  if (repeated.length) {
    say("import-error", `Aynı adlı birden çok dosya var (${repeated.slice(0, 4).join(", ")}); hangisi hangi çekimin, anlaşılamaz. Her çekimin klasörünü ayrı ayrı aç.`);
    return;
  }
  const form = new FormData();
  for (const file of files) form.append("files", file, pathOf(file));
  const size = sizeOf(files), left = skipped ? ` · görüntü olmayan ${skipped} dosya atlandı` : "";
  sending = new AbortController();
  $("dropzone").hidden = true;
  $("sending").hidden = false;
  $("sending-cancel").focus();
  const onProgress = (share) => {
    const percent = Math.round(share * 100);
    $("sending-bar").value = share;
    if (share === 1) $("sending-bar").removeAttribute("value");       // how long reading takes is not known
    $("sending-title").textContent = share < 1 ? "Dosyalar alınıyor" : "Kesitler okunuyor, seriler ayrılıyor";
    $("sending-text").textContent = `${files.length} dosya · ${megabytes(size)}${share < 1 ? ` · %${percent}` : ""}${left}`;
  };
  onProgress(0);
  try {
    const { blob } = await sendFiles("/api/imports", form, { onProgress, signal: sending.signal });
    current = JSON.parse(await blob.text());
    location.hash = "#/yeni/eslestir";
  } catch (error) {
    if (error.name !== "AbortError") say("import-error", error.message);
  } finally {
    sending = null;
    $("dropzone").hidden = false;
    $("sending").hidden = true;
    if (!current) $("pick-folder").focus();
  }
}

// ---- which series is what -----------------------------------------------------------------
export function renderImport() {
  say("mapping-error", "");
  const { studies } = current;
  $("study-pick").hidden = studies.length < 2;
  $("study-list").replaceChildren(...studies.map((s, i) => {
    const input = el("input", { type: "radio", name: "study", value: s.key, checked: i === 0 });
    input.addEventListener("change", () => openStudy(s));
    const date = isoDate(s.study_date);
    return el("label", { className: "study" }, input, el("span", {}, el("strong", {}, date ? dateTr(date) : s.label ? `Klasör: ${s.label}` : `Çekim ${i + 1} (tarih yok)`),
      el("small", {}, `${s.series.length} seri`)));
  }));
  $("import-patient").value = $("import-name").value = "";
  $("mapping-model").hidden = state.model?.supports_missing !== false && Boolean(state.model?.available);
  $("mapping-model").textContent = state.model?.available
    ? "Yüklü model dört sekansın dördünü de ister. Biri eksikse analiz yapılamaz."
    : state.model?.problem ?? "Model dosyası bulunamadı; eşleştirmeye bakabilirsin ama analiz başlatılamaz.";
  const until = /T(\d\d:\d\d)/.exec(current.expires_at ?? "")?.[1];
  $("mapping-until").textContent = `Dosyaların geçici kopyası onayladığında ya da vazgeçtiğinde silinir${until ? `, en geç ${until}'de` : ""}. Kendi dosyaların yerinde kalır.`;
  openStudy(studies[0]);
}

function openStudy(next) {
  study = next;
  roles = guessedRoles(study);
  $("import-date").value = isoDate(study.study_date);
  $("series-title").textContent = `Bulunan seriler (${study.series.length})`;
  render();
}

const seriesOf = (key) => study.series.find((s) => s.key === key) ?? null;
const labelOf = (series) => series.label?.trim() || "Adsız seri";

function give(role, key) {
  const before = roles;
  roles = assign(roles, role, key);
  render();
  const swapped = SEQUENCES.filter((r) => r !== role && before[r] !== roles[r]);
  $("mapping-live").textContent = [key ? `${SEQUENCE_LABEL[role]}: ${labelOf(seriesOf(key))}.` : `${SEQUENCE_LABEL[role]} boş bırakıldı.`,
    ...swapped.map((r) => (roles[r] ? `${SEQUENCE_LABEL[r]} yer değiştirdi: ${labelOf(seriesOf(roles[r]))}.` : `${SEQUENCE_LABEL[r]} boş kaldı.`))].join(" ");
}

function preview(series, alt) {
  const frame = el("div", { className: "preview" });
  if (!series) return frame;
  if (!usable(series)) { frame.append(el("span", {}, "Önizleme yok")); return frame; }      // the server has none
  const image = el("img", { alt, src: `/api/imports/${encodeURIComponent(current.id)}/preview/${encodeURIComponent(series.key)}.png`, decoding: "async" });
  image.addEventListener("error", () => frame.replaceChildren(el("span", {}, "Önizleme yok")));
  frame.append(image);
  return frame;
}

function render() {
  // The page is built anew after each choice; the control in use must keep the focus.
  const held = document.activeElement?.dataset?.hold;
  $("role-cards").replaceChildren(...SEQUENCES.map(roleCard));
  $("series-list").replaceChildren(...study.series.map(seriesRow));
  const { ready, tone, text } = mappingState(roles, state.model);
  $("mapping-state").textContent = text;
  $("mapping-state").dataset.tone = tone;
  $("mapping-confirm").disabled = !ready;
  $("mapping-model").className = tone ? "notice notice-warn" : "fine";       // a requirement that is met is no alarm
  if (held) $("view-import").querySelector(`[data-hold="${CSS.escape(held)}"]`)?.focus({ preventScroll: true });
}

function roleCard(role) {
  const series = seriesOf(roles[role]), guess = study.guess?.[role], name = SEQUENCE_LABEL[role];
  const select = el("select", { className: "select", "aria-label": `${name} için seri`, "data-hold": `card-${role}` },
    new Option("Boş", ""),
    ...study.series.filter(usable).map((s) => {
      const taken = SEQUENCES.find((r) => r !== role && roles[r] === s.key);
      return new Option(`${labelOf(s)}${taken ? ` (şu an ${SEQUENCE_LABEL[taken]})` : ""}`, s.key);
    }));
  select.value = series?.key ?? "";
  select.addEventListener("change", () => give(role, select.value || null));
  const guessed = guess?.key && guess.key === series?.key;
  const why = guessed ? ["Tahmin", guess.reason] : series ? ["Senin seçimin", ""]
    : guess?.key ? ["Boş", ""] : ["Emin olunamadı", guess?.reason || "Uygun bir seri bulunamadı. Varsa listeden seç."];
  const picture = preview(series, series ? `${name} için seçilen serinin orta kesiti` : "");
  if (!series) picture.append(el("span", {}, "Seçilmedi"));
  return el("li", { className: `role-card${series ? "" : " is-empty"}` },
    el("header", {}, el("h2", {}, name), el("span", {}, LOOKS[role])),
    picture, select,
    el("p", { className: "fine facts-line" }, series ? seriesFacts(series) : ""),
    el("p", { className: "why" }, el("strong", {}, why[0]), why[1] ? `: ${why[1]}` : ""));
}

function seriesRow(series) {
  const ok = usable(series), name = labelOf(series);
  const pick = ok && el("div", { className: "segmented", role: "group", "aria-label": `${name}: hangi sekans?` },
    ...SEQUENCES.map((role) => {
      const on = roles[role] === series.key;
      const button = el("button", { type: "button", "aria-pressed": String(on), "data-hold": `row-${series.key}-${role}` }, SEQUENCE_LABEL[role]);
      button.addEventListener("click", () => give(role, on ? null : series.key));
      return button;
    }));
  return el("li", { className: ok ? "" : "is-unusable" }, preview(series, ""),
    el("div", { className: "series-text" }, el("strong", {}, name), el("span", { className: "fine" }, seriesFacts(series)),
      series.problem && el("span", { className: "series-problem" }, `Kullanılamaz: ${series.problem}`),
      ...(series.warnings ?? []).map((w) => el("span", { className: "series-problem" }, w.message))),
    pick || "");
}

async function confirm(event) {
  say("mapping-error", "");
  try {
    const created = await busy(event.currentTarget, () => sendJson(`/api/imports/${encodeURIComponent(current.id)}/case`, "POST", {
      study: study.key, roles, name: $("import-name").value, patient: $("import-patient").value, study_date: $("import-date").value,
    }));
    if (!created) return;
    sessionStorage.setItem(importedKey(created.id), "1");
    current = null;                                // the server has emptied the folder itself
    location.hash = `#/vaka/${created.id}`;
  } catch (error) {
    if (error.status !== 404) return say("mapping-error", error.message);
    // The hour is over, or the program was started again.
    current = null;
    location.hash = "#/yeni";
    say("import-error", error.message);
  }
}

// Leaving without a case: the copies on the server go at once. ``keepalive`` lets this finish while the page closes.
export function dropImport() {
  sending?.abort();
  if (!current) return;
  api(`/api/imports/${encodeURIComponent(current.id)}`, { method: "DELETE", keepalive: true }).catch(() => {});
  current = study = null;
}

// ---- wiring ------------------------------------------------------------------------------------
export function wireImport() {
  for (const [button, input] of [["pick-folder", "folder-input"], ["pick-files", "scan-input"]]) {
    $(button).addEventListener("click", () => $(input).click());
    $(input).addEventListener("change", () => { const files = [...$(input).files]; $(input).value = ""; sendScan(files); });
  }
  $("sending-cancel").addEventListener("click", () => sending?.abort());
  $("mapping-confirm").addEventListener("click", confirm);
  $("mapping-cancel").addEventListener("click", () => { dropImport(); location.hash = "#/yeni"; });

  // A scan may be dropped anywhere on the start screen. Elsewhere a dropped file must not make the browser open it.
  const zone = $("dropzone"), over = (e) => !$("view-start").hidden && !sending && !e.target.closest?.("#ready-form");
  window.addEventListener("dragover", (e) => { e.preventDefault(); zone.classList.toggle("is-over", over(e)); });
  window.addEventListener("dragleave", (e) => { if (!e.relatedTarget) zone.classList.remove("is-over"); });
  window.addEventListener("drop", async (e) => {
    e.preventDefault();
    zone.classList.remove("is-over");
    if (!over(e) || document.querySelector("dialog[open]")) return;
    try { sendScan(await droppedFiles(e.dataTransfer)); } catch { say("import-error", "Bırakılan klasör okunamadı. “Klasör seç” ile dene."); }
  });
  window.addEventListener("pagehide", dropImport);
}
