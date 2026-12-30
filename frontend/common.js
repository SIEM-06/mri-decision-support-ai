// Shared state, small page helpers and the API client. Imported by every other module.

export const $ = (id) => document.getElementById(id);
export { SEQUENCES, SEQUENCE_LABEL } from "./sequences.js";

// Mask label values and how they are drawn. Order matters for the composition bar.
export const LAYERS = [
  { value: 2, name: "Ödem / kontrast tutmayan", rgb: [239, 159, 39] },
  { value: 1, name: "Nekrotik çekirdek", rgb: [55, 138, 221] },
  { value: 4, name: "Kontrast tutan", rgb: [226, 75, 74] },
];

export const state = {
  model: null,
  caseId: null,
  current: null,          // the open case as returned by the server
  sequence: "flair",
  view: "multi",
  visible: { 1: true, 2: true, 4: true },
  opacity: 0.55,
  verdict: null,
  maskOff: false,         // "M": hide the whole mask without touching the per-layer boxes
  cases: [],              // last case list from the server (for the selector and comparison)
  compare: null,          // the comparison on screen, as returned by /api/compare
  files: {},              // sequence -> File chosen in the upload form
  loadToken: 0,           // guards against a slow volume load finishing after a newer one
};

export { dateTr, number, signed } from "./format.js";

// ---- page helpers ----------------------------------------------------------
// el("li", {className: "x"}, "text", child): a new element. Text always goes in as text, never as HTML,
// because names and notes are typed by people. Unknown properties (aria-*, data-*) become attributes.
export function el(tag, props = {}, ...children) {
  const node = document.createElement(tag);
  for (const [key, value] of Object.entries(props)) {
    if (key in node) node[key] = value;
    else node.setAttribute(key, value);
  }
  node.append(...children.filter((c) => c !== null && c !== undefined && c !== "" && c !== false));
  return node;
}

// Text into an element, hidden when there is nothing to say.
export function say(id, text) {
  $(id).textContent = text;
  $(id).hidden = !text;
}

// Run an async action with its button marked busy, so it cannot be started twice.
export async function busy(button, action) {
  if (button?.getAttribute("aria-busy") === "true") return undefined;
  button?.setAttribute("aria-busy", "true");
  try {
    return await action();
  } finally {
    button?.removeAttribute("aria-busy");
  }
}

export const sendJson = (path, method, body) =>
  api(path, { method, headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });

// ---- api -----------------------------------------------------------------
export async function api(path, options = {}) {
  let response;
  try {
    response = await fetch(path, options);
  } catch {
    throw new Error("Sunucuya ulaşılamıyor. NeuraScan'i başlatan pencere açık mı?");
  }
  if (!response.ok) throw serverError(response.status, await response.text().catch(() => ""));
  return response.status === 204 ? null : response.json();   // 204: deleted, no body
}

function serverError(status, text) {
  let detail = `Sunucu hatası (${status}).`;
  try {
    const body = JSON.parse(text);
    if (typeof body.detail === "string") detail = body.detail;
    else if (Array.isArray(body.detail)) detail = "Gönderilen bilgiler eksik ya da hatalı.";
  } catch { /* keep the generic message */ }
  return Object.assign(new Error(detail), { status });
}

// Send files with a progress report, which fetch() cannot give. ``onProgress(share)``: 0..1 of the bytes sent; at 1 the
// server is still reading them. Resolves with { blob, fileName }; ``signal`` cancels.
export function sendFiles(path, form, { onProgress = () => {}, signal } = {}) {
  return new Promise((resolve, reject) => {
    const request = new XMLHttpRequest();
    request.open("POST", path);
    request.responseType = "blob";
    request.upload.addEventListener("progress", (e) => { if (e.lengthComputable) onProgress(e.loaded / e.total); });
    request.upload.addEventListener("load", () => onProgress(1));
    request.addEventListener("load", async () => {
      if (request.status >= 400) return reject(serverError(request.status, await request.response.text()));
      const named = /filename="([^"]+)"/.exec(request.getResponseHeader("Content-Disposition") ?? "");
      return resolve({ blob: request.response, fileName: named?.[1] ?? null });
    });
    request.addEventListener("error", () => reject(new Error("Dosyalar gönderilemedi. NeuraScan'i başlatan pencere açık mı?")));
    request.addEventListener("abort", () => reject(Object.assign(new Error("Vazgeçildi."), { name: "AbortError" })));
    signal?.addEventListener("abort", () => request.abort());
    request.send(form);
  });
}

