// The change map in the panel: asking for it, waiting, why there is none, the numbers. The pictures are in viewer.js.
// One map belongs to one pair of studies and to the masks they have now.

import { $, api, el, sendJson, state } from "./common.js";
import { alignmentText, changeBars, changeSentence, mapSequence, otherWarnings, refusalText } from "./change-core.js";
import { duration, volumeText } from "./format.js";
import { classSample } from "./viewer-change.js";
import * as V from "./viewer.js";

const POLL_MS = 1500;
let pair = null;                // { earlier, later }: ids of the comparison on screen
let change = null;              // the server's last answer for this pair, or null
let since = 0;                  // when the user asked for it
let timer = null;
let opening = false;
let maskOf = null;              // when the open case's mask was last corrected, at the time this pair was shown

const correctedAt = (item) => item?.correction?.saved_at ?? null;

// Which map a pair has is remembered for this browser tab, so that coming back shows it at once. A new
// correction makes it outdated: the server would make another one.
const memory = (p) => `neurascan-change-${p.earlier}-${p.later}`;
export function forgetMaps(caseId) {
  for (const name of Object.keys(sessionStorage))
    if (name.startsWith("neurascan-change-") && name.includes(caseId)) sessionStorage.removeItem(name);
}

export async function showChange(earlier, later) {
  if (pair?.earlier === earlier && pair?.later === later) return;
  hideChange();
  const mine = (pair = { earlier, later });
  maskOf = correctedAt(state.current);
  render();
  const key = sessionStorage.getItem(memory(mine));
  if (!key) return;
  const known = await api(`/api/change/${encodeURIComponent(key)}`).catch(() => null);
  if (pair !== mine || change) return;
  if (known) take(known, { open: false });
  else sessionStorage.removeItem(memory(mine));
}

export function hideChange() {
  clearTimeout(timer);
  pair = change = null;
  $("change").replaceChildren();
  followViewer();
}

async function start(button) {
  const mine = pair;
  button.setAttribute("aria-busy", "true");
  since = Date.now();
  try {
    const answer = await sendJson("/api/change", "POST", mine);
    if (pair !== mine) return;
    sessionStorage.setItem(memory(mine), answer.key);
    take(answer, { open: true });
  } catch (error) {
    if (pair === mine) take({ status: "failed", error: error.message }, { open: false });
  }
}

function take(answer, { open }) {
  const wasRunning = change?.status === "running";
  if (answer.status !== "running") since = 0;
  change = answer;
  if (answer.status !== "running") {
    render(wasRunning || open);
    if (answer.status === "done" && open) openMap();
    return;
  }
  since ||= Date.now();
  if (!wasRunning) render(open);
  else $("change-time").textContent = duration((Date.now() - since) / 1000);
  const mine = pair;
  clearTimeout(timer);
  timer = setTimeout(async () => {
    const next = await api(`/api/change/${encodeURIComponent(answer.key)}`).catch((error) => (error.status === 404 ? { status: "failed", error: error.message } : answer));
    if (pair === mine) take({ key: answer.key, ...next }, { open });
  }, POLL_MS);
}

// ``focus``: the element the user pressed is about to disappear; keep the keyboard in this section.
function render(focus = false) {
  const box = $("change");
  // The comparison says that the scans are not aligned; once there is a map, that is no longer the whole truth.
  $("compare-note").hidden = change?.status === "done";
  followViewer();
  const views = { running, done, refused, failed };
  box.replaceChildren(el("h3", { id: "change-title", tabIndex: -1 }, "Değişim haritası"), ...(views[change?.status] ?? offer)().filter(Boolean));
  if (focus && (document.activeElement === document.body || box.contains(document.activeElement))) $("change-title").focus({ preventScroll: true });
}

function startButton(text, primary = false) {
  const button = el("button", { type: "button", className: `btn${primary ? " btn-primary" : ""}` }, text);
  button.addEventListener("click", () => start(button));
  return button;
}

const offer = () => [
  el("p", {}, "Önceki çekimi sonrakinin üzerine oturtur; tümörün nerede büyüdüğünü ve nerede küçüldüğünü gösterir."),
  el("div", { className: "actions" }, startButton("Değişim haritasını çıkar", true)),
];

const running = () => [
  el("p", { className: "working", role: "status" }, el("span", { className: "pulse", "aria-hidden": "true" }), "Çekimler üst üste oturtuluyor ve karşılaştırılıyor"),
  el("p", { className: "fine" }, el("span", { id: "change-time", className: "num" }, duration((Date.now() - since) / 1000)),
    " · Dört çekirdekli bir bilgisayarda 20-24 saniye sürdü; seninkinde farklı olabilir. Bu sırada çalışmaya devam edebilirsin."),
];

const refused = () => [
  el("div", { className: "notice notice-warn", role: "status" }, el("strong", {}, "Harita çıkarılmadı. "), refusalText(change)),
  el("p", { className: "fine" }, [alignmentText(change.result?.registration), "Yanlış bir harita göstermemek için uyum 0,38'in altındaysa durulur."].filter(Boolean).join(". ")),
  el("p", { className: "fine" }, "Yukarıdaki hacim karşılaştırması bundan etkilenmez."),
];

const failed = () => [
  el("p", { className: "error", role: "alert" }, change.error || "Harita hesaplanamadı."),
  el("div", { className: "actions" }, startButton("Yeniden dene")),
];

function done() {
  const { result } = change;
  const { below, near, title, text } = changeSentence(result, "WT");
  const open = el("button", { type: "button", className: "btn btn-primary", id: "change-open" }, "Haritayı aç");
  open.addEventListener("click", () => (V.changeMapOpen() === change.key ? V.closeSideBySide() : openMap()));
  const foci = result.new_foci ?? [], warnings = otherWarnings(result);
  requestAnimationFrame(followViewer);          // the button below is not on the page yet
  return [
    el("p", { className: `change-verdict${below || near ? " is-below" : ""}` }, el("strong", {}, title), " ", text),
    bars(result),
    foci.length ? el("div", { className: "foci" }, el("h4", {}, foci.length === 1 ? "1 yeni ayrı odak" : `${foci.length} yeni ayrı odak`),
      el("ol", {}, ...foci.map((focus, i) => {
        const button = el("button", { type: "button", title: "Haritada bu odağa git" }, el("span", { className: "num" }, String(i + 1)),
          el("span", {}, "Önceki tümöre değmiyor"), el("span", { className: "num" }, `${volumeText(focus.volume_cm3)} cm³`), el("span", { className: "go" }, "Git"));
        button.addEventListener("click", async () => { if (await openMap()) V.viewer.jump(focus.key_mm); });
        return el("li", {}, button);
      }))) : null,
    warnings.length ? el("ul", { className: "cautions" }, ...warnings.map((w) => el("li", {}, w.message))) : null,
    el("div", { className: "actions" }, open),
    el("details", {}, el("summary", {}, "Sayılar ve yöntem"), table(result),
      el("p", { className: "fine" }, `${alignmentText(result.registration)}. Uyum: iki görüntüdeki kenarların örtüşmesi, 1 tam örtüşme; doğruluk yüzdesi değildir.`),
      el("p", { className: "fine" }, "Belirsizlik: tümör yüzeyinde 1 mm'lik kenar payının hacmi."),
      result.note && el("p", { className: "fine" }, result.note)),
  ];
}

// "Küçülen + kalan" is the earlier tumour, "kalan + büyüyen" the later one; all bars share one scale.
function bars(result) {
  const rows = changeBars(result);
  return el("div", { className: "change-bars" },
    el("ul", { className: "legend" }, ...(rows[0]?.parts ?? []).map(({ layer }) => el("li", { title: layer.about }, classSample(layer), layer.name))),
    ...rows.map((row) => el("div", { className: "change-bar" },
      el("p", {}, el("span", {}, row.name), row.below && el("em", {}, "belirsizliğin altında")),
      el("div", { className: "bar", "aria-hidden": "true" }, ...row.parts.filter((p) => p.share > 0).map(({ layer, share }) => {
        const part = classSample(layer);
        part.style.width = `${share * 100}%`;
        return part;
      })),
      el("dl", {}, ...row.parts.map(({ layer, cm3 }) => el("div", {}, el("dt", {}, layer.name), el("dd", { className: "num" },
        signedVolume(layer.key, cm3))))))));
}

// "<0,1" and "0,0" stay without a sign.
const signedVolume = (key, cm3) => (cm3 < 0.05 ? "" : { grown_cm3: "+", shrunk_cm3: "−" }[key] ?? "") + volumeText(cm3);

function table(result) {
  const head = ["cm³", "Önceki", "Küçülen", "Kalan", "Büyüyen", "Sonraki", "Belirsizlik"];
  return el("div", { className: "table-scroll" }, el("table", { className: "table" },
    el("thead", {}, el("tr", {}, ...head.map((t) => el("th", { scope: "col" }, t)))),
    el("tbody", {}, ...changeBars(result).map(({ region, name, limit }) => {
      const r = result.regions[region];
      return el("tr", {}, el("th", { scope: "row" }, name),
        ...[r.earlier_cm3, r.shrunk_cm3, r.stable_cm3, r.grown_cm3, r.later_cm3, limit].map((v) => el("td", {}, volumeText(v))));
    }))));
}

// true when the map is on screen.
async function openMap() {
  if (V.changeMapOpen() === change?.key) return true;
  if (opening || change?.status !== "done" || V.hasUnsavedCorrection()) return false;
  opening = true;
  const mine = pair, { key, result } = change, caseId = state.caseId;
  try {
    const [earlier, later] = await Promise.all([mine.earlier, mine.later].map((id) => api(`/api/cases/${id}`)));
    if (pair !== mine || state.caseId !== caseId) return false;
    const opened = await V.openChangeMap({ key, result, sequence: mapSequence(change, earlier, later) }, earlier, later);
    $("change").scrollIntoView({ block: "nearest" });
    document.querySelector(".viewer").scrollIntoView({ block: "nearest" });      // on a narrow window the pictures are above
    return opened;
  } catch (error) {
    $("compare-status").textContent = error.message;
    return false;
  } finally {
    opening = false;
  }
}

// The two buttons for the map, in the toolbar and in the panel, say what a press will do.
function followViewer() {
  const button = $("change-open"), bar = $("map-button"), open = Boolean(change?.key) && V.changeMapOpen() === change.key;
  bar.hidden = !pair;
  bar.setAttribute("aria-busy", String(change?.status === "running"));
  bar.textContent = open ? "Haritayı kapat" : change?.status === "running" ? "Harita hazırlanıyor" : "Değişim haritası";
  if (!button) return;
  button.textContent = open ? "Haritayı kapat" : "Haritayı aç";
  button.classList.toggle("btn-primary", !open);
}

// H: open the map, close it, or ask for it when there is none yet.
export function toggleMap() {
  if (!pair) return;
  if (V.changeMapOpen()) V.closeSideBySide();
  else if (change?.status === "done") openMap();
  else {
    $("change").scrollIntoView({ block: "nearest" });       // progress, or why there is no map, is said there
    if (!change) $("change").querySelector("button")?.click();
  }
}

document.addEventListener("neurascan:side-by-side", followViewer);
document.addEventListener("neurascan:case-updated", (e) => {
  // Only a new drawing makes a map outdated, not a finished stability check.
  if (!pair || e.detail?.id !== state.caseId || correctedAt(e.detail) === maskOf) return;
  forgetMaps(e.detail.id);
  if (V.changeMapOpen()) V.closeSideBySide();
  hideChange();
});
