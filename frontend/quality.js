// How good is the model? Two different things, kept apart on purpose:
//   the model block  - results on the test patients: a group result, says nothing certain about this patient
//   the stability    - does the model draw this scan the same way when it is mirrored? Not a confidence value.

import { $, api, el, state } from "./common.js";
import { REGIONS, REGION_NAME, hd95Text, isCorrected, modelChip, number, numberOr, suffix, volumeText } from "./format.js";
import { stripPlot } from "./charts.js";
import * as V from "./viewer.js";

// ---- chip in the top bar ---------------------------------------------------------
export async function refreshModel() {
  const model = (state.model = await api("/api/model"));
  const { text, tone, title } = modelChip(model);
  Object.assign($("model-chip"), { textContent: text, title });
  $("model-chip").dataset.tone = tone;
  return model;
}

// ---- model block -------------------------------------------------------------------
export const renderModel = () => fillModel($("model-body"), state.current.model);

// On the other screens the button in the top bar opens the same results in a window.
export function openModelDialog() {
  if (!state.model || document.querySelector("dialog[open]")) return;
  $("model-dialog").showModal();                  // first, so that the charts know how wide they may be
  fillModel($("model-dialog-body"), state.model.available ? state.model : null);
}

function fillModel(body, model) {
  const parts = [];
  if (body.id === "model-dialog-body" && !model) {
    body.replaceChildren(el("p", {}, "Model dosyası bulunamadı. best_model.pt dosyasını models/ klasörüne koyup sayfayı yenile."));
    return;
  }
  const line = ["3D SegResNet", model?.name, model?.epoch && `epoch ${model.epoch}`].filter(Boolean).join(" · ");
  parts.push(el("p", { className: "model-line" }, line));

  if (model?.is_demo) {
    parts.push(el("p", {}, "Sahte veriyle eğitilmiş demo modeldir."));
  } else if (!model?.test_dice) {
    parts.push(el("p", {}, "Bu modelin test başarısı ölçülmedi."));
  } else {
    if (model.test_unverified)
      parts.push(el("p", { className: "notice notice-warn" }, "Aşağıdaki puanların bu model dosyasıyla ölçüldüğü doğrulanamadı."));
    parts.push(...(model.test_stats ? testResults(model.test_stats, body.clientWidth || 320) : meansOnly(model)));
  }
  if (model?.external)
    parts.push(el("p", { className: "fine" }, `Başka bir hastanenin ${model.external.cases} hastasında ortalama Dice: ` +
      REGIONS.map((r) => `${REGION_NAME[r].toLocaleLowerCase("tr")} ${numberOr(model.external.dice[r], 2)}`).join(", ") + "."));
  parts.push(el("p", { className: "fine" }, "Yalnızca glioma vakalarıyla eğitildi. Başka hastalıkları tanımaz."));
  body.replaceChildren(...parts);
}

// Older summaries only have averages.
function meansOnly(model) {
  const hd95 = hd95Text(model);
  return [
    el("p", {}, `${model.test_cases ?? "?"} test hastasında ortalama Dice: ` +
      REGIONS.map((r) => `${REGION_NAME[r].toLocaleLowerCase("tr")} ${numberOr(model.test_dice[r], 2)}`).join(", ") + "."),
    hd95 && el("p", { className: "fine" }, `Ortalama HD95 (mm): ${hd95}.`),
    el("p", { className: "group-note" }, "Grup sonucu, tek bir hastanın güveni değildir."),
  ].filter(Boolean);
}

function testResults(stats, width) {
  const rows = REGIONS.map((r) => {
    const s = stats.regions[r];
    return el("div", { className: "strip-row" },
      el("div", { className: "strip-head" }, el("span", {}, REGION_NAME[r]),
        el("span", {}, el("strong", { className: "num" }, number(s.mean, 2)),
          el("span", { className: "num fine" }, ` %95 GA ${number(s.ci95[0], 2)}–${number(s.ci95[1], 2)}`))),
      stripPlot(REGION_NAME[r], s, width),
      el("p", { className: "fine" }, s.below_half ? `${stats.n} hastanın ${s.below_half}'${suffix(s.below_half)} 0,5'in altında.` : "0,5'in altında hasta yok."));
  });
  const undefinedHd95 = REGIONS.filter((r) => stats.regions[r].hd95_undefined);
  const table = (name, value) => el("tr", {}, el("th", { scope: "row" }, name), ...REGIONS.map((r) => el("td", {}, value(stats.regions[r]))));
  return [
    el("p", {}, `${stats.n} test hastasının Dice değerleri. 1 uzmanla tam örtüşme, 0 hiç örtüşmeme.`),
    el("p", { className: "group-note" }, "Grup sonucu, tek bir hastanın güveni değildir."),
    ...rows,
    el("div", { className: "strip-scale num", "aria-hidden": "true" }, el("span", {}, "0"), el("span", {}, "0,5"), el("span", {}, "1")),
    el("ul", { className: "legend" },
      el("li", {}, el("span", { className: "sign" }, "●"), "Bir hasta"),
      el("li", {}, el("span", { className: "sign" }, "┃"), "Ortalama ve %95 güven aralığı (GA)")),
    el("p", { className: "fine" }, undefinedHd95.length
      ? `HD95 tanımsız: ${undefinedHd95.map((r) => `${REGION_NAME[r].toLocaleLowerCase("tr")} bölgede ${stats.regions[r].hd95_undefined} hasta`).join(", ")}. Bu hastalarda bölge ya hiç bulunmadı ya da olmadığı halde çizildi.`
      : "HD95 her hastada tanımlı."),
    el("details", {}, el("summary", {}, "Tablo olarak göster"),
      el("div", { className: "table-scroll" }, el("table", { className: "table table-tight" },
        el("thead", {}, el("tr", {}, el("th", { scope: "col" }, ""), ...["Tüm", "Çekirdek", "Kontrast"].map((t) => el("th", { scope: "col" }, t)))),
        el("tbody", {},
          table("Ortalama Dice", (s) => number(s.mean, 2)),
          table("%95 GA", (s) => `${number(s.ci95[0], 2)}–${number(s.ci95[1], 2)}`),
          table("Ortanca Dice", (s) => number(s.median, 2)),
          table("0,5 altı", (s) => String(s.below_half)),
          table("Dice 0", (s) => String(s.zero)),
          table("Ortanca HD95, mm", (s) => numberOr(s.hd95_median)),
          table("HD95 tanımsız", (s) => String(s.hd95_undefined)))))),
  ];
}

// ---- stability ------------------------------------------------------------------------
let timer = null;
let onMap = false;

export function stopStability() {
  clearTimeout(timer);
  timer = null;
  onMap = false;
  V.setStabilityVisible?.(false);
}

export function renderStability() {
  const { stability, provenance } = state.current;
  const status = stability?.status;
  const box = $("stability");
  const about = el("p", { className: "fine" }, "Model aynı çekimi dört ayna görünümünde yeniden çizer. Çizimlerin ayrıldığı yerler dikkat ister; hepsinin aynı hatayı yapması da mümkündür.");

  if (status === "done") {
    const v = stability.volumes_cm3 ?? {};
    box.replaceChildren(
      el("table", { className: "table" },
        el("thead", {}, el("tr", {}, el("th", { scope: "col" }, `${stability.views} görünüm, cm³`), el("th", { scope: "col" }, "En az"), el("th", { scope: "col" }, "En çok"))),
        el("tbody", {}, ...REGIONS.map((r) => el("tr", {}, el("th", { scope: "row" }, REGION_NAME[r]),
          el("td", {}, volumeText(v[r]?.min)), el("td", {}, volumeText(v[r]?.max)))))),
      ...(Number.isFinite(stability.disagree_cm3) ? [el("p", {}, "Görünümlerin ayrıldığı hacim: ", el("span", { className: "num" }, `${volumeText(stability.disagree_cm3)} cm³`))] : []),
      ...(V.setStabilityVisible ? [mapToggle()] : []),
      about,
      ...(isCorrected(state.current) ? [el("p", { className: "fine" }, "Modelin kendi çizimi için hesaplandı; düzeltmeni kapsamaz.")] : []));
    return;
  }
  if (status === "running") {
    box.replaceChildren(
      el("p", { className: "working", role: "status" }, el("span", { className: "pulse", "aria-hidden": "true" }), "Hesaplanıyor. İşlemcide birkaç dakika sürer."),
      el("p", { className: "fine" }, "Bu sırada çalışmaya devam edebilirsin."));
    clearTimeout(timer);
    timer = setTimeout(pollStability, 2000);
    return;
  }
  // The map only means something for the weights that drew this mask.
  if (!provenance?.model_sha256 || provenance.model_sha256 !== state.model?.sha256) {
    box.replaceChildren(about, el("p", {}, state.model?.available
      ? "Bu vaka şu anki model dosyasıyla analiz edilmediği için hesaplanamaz."
      : "Hesaplamak için model dosyası gerekir."));
    return;
  }
  const button = el("button", { className: "btn", type: "button" }, status === "failed" ? "Yeniden dene" : "Kararsızlığı hesapla");
  const problem = el("p", { className: "error", role: "alert", hidden: status !== "failed" }, stability?.error ?? "");
  button.addEventListener("click", () => startStability(button, problem));
  box.replaceChildren(about, problem, el("div", { className: "actions" }, button, el("span", { className: "fine" }, "İşlemcide birkaç dakika sürer.")));
}

// The viewer's toolbar has a button for the same map; the box follows it.
function followToolbar() {
  const button = $("tool-stability");
  if (!button) return;
  new MutationObserver(() => {
    onMap = button.getAttribute("aria-pressed") === "true";
    const box = $("stability").querySelector("input");
    if (box) box.checked = onMap;
  }).observe(button, { attributes: true, attributeFilter: ["aria-pressed"] });
}
followToolbar();

function mapToggle() {
  const input = el("input", { type: "checkbox", checked: onMap });
  input.addEventListener("change", () => { onMap = input.checked; V.setStabilityVisible(onMap); });
  return el("label", { className: "check" }, input, "Ayrılan yerleri görüntüde göster");
}

async function startStability(button, problem) {
  const caseId = state.caseId;
  button.setAttribute("aria-busy", "true");
  problem.hidden = true;
  try {
    const latest = await api(`/api/cases/${caseId}/stability`, { method: "POST" });
    if (state.caseId !== caseId) return;
    state.current = latest;
    renderStability();
  } catch (error) {
    problem.textContent = error.message;
    problem.hidden = false;
    button.removeAttribute("aria-busy");
  }
}

async function pollStability() {
  const caseId = state.caseId;
  const latest = await api(`/api/cases/${caseId}`).catch(() => null);
  if (state.caseId !== caseId || timer === null) return;
  if (latest?.stability?.status === "running" || !latest) {
    timer = setTimeout(pollStability, 2000);        // still working, or the server is briefly busy
    return;
  }
  // The viewer needs to know too, before it can show the map.
  document.dispatchEvent(new CustomEvent("neurascan:case-updated", { detail: latest }));
}
