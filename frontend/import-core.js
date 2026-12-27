// Opening a hospital scan, the part without a screen: which files to send, who gets which series, wording.
// Tested in tests/js. Everything the server read from the files is untrusted text; it is only ever put on screen
// with textContent.

import { SEQUENCES, SEQUENCE_LABEL } from "./sequences.js";
import { number } from "./format.js";

// Hospital discs carry a viewer program and web pages next to the images. DICOM files often have no ending at all
// or a number, so files are only left out when their ending says for certain that they are something else.
const NOT_A_SCAN = /\.(exe|dll|msi|bat|cmd|com|sys|ini|inf|cab|jar|js|css|html?|xml|json|txt|csv|rtf|pdf|docx?|xlsx?|pptx?|jpe?g|png|gif|bmp|ico|svg|tiff?|avi|mpe?g|mp4|wmv|mov|mp3|wav|lnk|url|db|log|chm|hlp|ttf|manifest|config)$/i;
const HIDDEN = /^(\.|thumbs\.db$|desktop\.ini$|dicomdir$)/i;

export function scanFiles(files) {
  const kept = [...files].filter((f) => f.size > 0 && !HIDDEN.test(f.name) && !NOT_A_SCAN.test(f.name));
  return { files: kept, skipped: files.length - kept.length };
}

// The name with its folders, where the browser knows them: chosen as a folder, or dropped (see droppedFiles).
export const pathOf = (file) => file.webkitRelativePath || file.droppedPath || file.name;

// Prepared folders use the same four names for every date. The server tells them apart by their folder; two NIfTI
// files with one name and no folder are refused before anything is sent. (DICOM says itself what it is.)
export function repeatedNames(files) {
  const seen = new Set(), twice = new Set();
  for (const file of files) {
    const name = pathOf(file), key = name.toLowerCase();
    if (!/\.nii(\.gz)?$/.test(key)) continue;
    if (seen.has(key)) twice.add(name);
    seen.add(key);
  }
  return [...twice];
}

export const sizeOf = (files) => files.reduce((sum, f) => sum + f.size, 0);
export const megabytes = (bytes) => (bytes >= 1e9 ? `${number(bytes / 1e9)} GB` : `${number(bytes / 1e6, bytes < 1e7 ? 1 : 0)} MB`);

// ---- who is what ---------------------------------------------------------------
export const usable = (series) => !series.problem;

// The server's guess as { flair: key|null, ... }. A guess for a series that cannot be used is no guess.
export function guessedRoles(study) {
  return Object.fromEntries(SEQUENCES.map((role) => {
    const key = study.guess?.[role]?.key ?? null;
    const series = study.series.find((s) => s.key === key);
    return [role, series && usable(series) ? key : null];
  }));
}

// Give a series to a role. One series cannot be two sequences: when it already has another role, the two swap.
export function assign(roles, role, key) {
  const next = { ...roles };
  const before = SEQUENCES.find((r) => r !== role && roles[r] === key && key !== null);
  if (before) next[before] = roles[role];
  next[role] = key;
  return next;
}

export const missingRoles = (roles) => SEQUENCES.filter((role) => !roles[role]);
const names = (roles) => roles.map((r) => SEQUENCE_LABEL[r]).join(", ");

// What stands beside the confirm button: { ready, tone, text }.
export function mappingState(roles, model) {
  const missing = missingRoles(roles);
  if (!model?.available) return { ready: false, tone: "warn", text: model?.problem ?? "Model dosyası yok; analiz başlatılamaz." };
  if (missing.length === SEQUENCES.length) return { ready: false, tone: "warn", text: "Hiç sekans seçilmedi." };
  if (missing.length && !model.supports_missing)
    return { ready: false, tone: "warn", text: `Eksik: ${names(missing)}. Bu model dört sekansın dördünü de ister.` };
  if (missing.length)
    return { ready: true, tone: "warn", text: `${names(missing)} olmadan analiz edilecek. Çizim daha az güvenilir olabilir.` };
  return { ready: true, tone: "", text: "Dört sekans da seçildi." };
}

// ---- wording ----------------------------------------------------------------------
const PLANE = { axial: "aksiyel", coronal: "koronal", sagittal: "sagital" };
const digits = (v) => number(v, Number(v.toFixed(1)) % 1 ? 1 : 0);

export function seriesFacts(series) {
  const voxel = (series.voxel_mm ?? []).filter((v) => v > 0);
  return [
    PLANE[series.plane], `${series.num_slices} kesit`,
    voxel.length === 3 && `${voxel.map(digits).join(" × ")} mm`,
    series.contrast_agent && "kontrast madde yazılı",
  ].filter(Boolean).join(" · ");
}

// "20080123" or "2008-01-23" -> "2008-01-23", what <input type="date"> wants. Anything else: "".
export function isoDate(value) {
  const found = /^(\d{4})-?(\d{2})-?(\d{2})$/.exec(value ?? "");
  return found ? found.slice(1).join("-") : "";
}
