// Taking the result out of the program: one dialog for JSON, FHIR and the two DICOM kinds.
// The DICOM files are drawn onto the hospital's own series, which is not kept here: it is asked for again.
// They carry the patient's identity, which is said before anything is made.

import { $, busy, el, say, sendFiles, state } from "./common.js";
import { droppedFiles } from "./import.js";
import { megabytes, scanFiles, sizeOf } from "./import-core.js";

const KINDS = {
  json: { name: "Ölçümler (JSON)", about: "Bütün ölçümler, kaynak bilgisi ve değerlendirme. Kendi çözümlemen için." },
  fhir: { name: "FHIR R4", about: "Hastane bilgi sistemleri için ölçümler. Vaka adı, etiket ve not yazılmaz." },
  seg: { name: "DICOM SEG", about: "Tümör çizimi, özgün MR serisinin üzerinde. PACS ve DICOM görüntüleyiciler için.", identity: true },
  sr: { name: "DICOM SR", about: "Hacimler, DICOM yapısal raporu olarak. Dayandığı çizimle (SEG) birlikte, ZIP içinde.", identity: true },
};
let kind = "json";
let source = [];                // the original files, picked again
let sending = null;             // AbortController while a DICOM file is being made

const link = { json: (id) => `/api/cases/${id}/export.json`, fhir: (id) => `/api/cases/${id}/export.fhir.json` };

// DICOM output needs the DICOM series the case was made from.
const dicomReason = () => {
  const from = state.current?.preparation?.source;
  if (from === "dicom") return "";
  return from === "nifti" ? "Bu vaka NIfTI dosyasından açıldı; üzerine yazılacak DICOM serisi yok."
    : "Bu vaka hazır görüntülerden açıldı; üzerine yazılacak DICOM serisi yok.";
};

export function openExports() {
  source = [];
  say("export-error", "");
  const reason = dicomReason();
  if (KINDS[kind].identity && reason) kind = "json";
  $("export-kinds").replaceChildren(...Object.entries(KINDS).map(([key, k]) => {
    const input = el("input", { type: "radio", name: "export-kind", value: key, checked: key === kind, disabled: Boolean(k.identity && reason) });
    input.addEventListener("change", () => { kind = key; render(); });
    return el("label", { className: "choice" }, input, el("span", {}, el("strong", {}, k.name), " ",
      k.identity && el("span", { className: "tag tag-quiet" }, "KİMLİK TAŞIR"), el("small", {}, k.identity && reason ? reason : k.about)));
  }));
  render();
  $("export-dialog").showModal();
}

function render() {
  const { identity } = KINDS[kind];
  $("export-dicom").hidden = !identity;
  $("export-files").textContent = source.length ? `${source.length} dosya seçildi · ${megabytes(sizeOf(source))}` : "Henüz seçilmedi.";
  $("export-save").textContent = identity ? "Hasta kimliğiyle kaydet" : "Kaydet";
  $("export-save").disabled = Boolean(identity && !source.length);
}

function choose(files) {
  source = scanFiles(files).files;
  say("export-error", source.length ? "" : "Seçilen yerde DICOM dosyası bulunamadı.");
  render();
}

function download(href, fileName) {
  const anchor = el("a", { href, download: fileName ?? "" });
  document.body.append(anchor);
  anchor.click();
  anchor.remove();
}

async function save() {
  const caseId = state.caseId;
  if (!KINDS[kind].identity) {
    download(link[kind](caseId));
    return $("export-dialog").close();
  }
  say("export-error", "");
  const form = new FormData();
  form.append("format", kind);
  for (const file of source) form.append("files", file, file.name);
  sending = new AbortController();
  try {
    const { blob, fileName } = await sendFiles(`/api/cases/${caseId}/dicom`, form, { signal: sending.signal,
      onProgress: (share) => { $("export-files").textContent = share < 1 ? `Dosyalar okunuyor: %${Math.round(share * 100)}` : "Çizim özgün seriye taşınıyor"; } });
    const url = URL.createObjectURL(blob);
    download(url, fileName ?? `neurascan-${kind}.${kind === "sr" ? "zip" : "dcm"}`);
    setTimeout(() => URL.revokeObjectURL(url), 60_000);
    $("export-dialog").close();
  } catch (error) {
    if (error.name !== "AbortError") say("export-error", error.message);
    render();
  } finally {
    sending = null;
  }
  return undefined;
}

export function wireExports() {
  $("export-button").addEventListener("click", openExports);
  $("export-save").addEventListener("click", (e) => busy(e.currentTarget, save));
  $("export-dialog").addEventListener("close", () => { sending?.abort(); source = []; });
  for (const [button, input] of [["export-folder", "export-folder-input"], ["export-pick", "export-file-input"]]) {
    $(button).addEventListener("click", () => $(input).click());
    $(input).addEventListener("change", () => { choose([...$(input).files]); $(input).value = ""; });
  }
  $("export-dicom").addEventListener("drop", async (e) => { e.preventDefault(); choose(await droppedFiles(e.dataTransfer)); });
}
