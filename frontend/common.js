// Shared state, small page helpers and the API client. Imported by every other module.

export const $ = (id) => document.getElementById(id);
export const SEQUENCES = ["flair", "t1", "t1ce", "t2"];
export const SEQUENCE_LABEL = { flair: "FLAIR", t1: "T1", t1ce: "T1ce", t2: "T2" };

// Mask label values and how they are drawn. Order matters for the composition bar.
export const LAYERS = [
  { value: 2, name: "Ödem", rgb: [239, 159, 39] },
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
  node.append(...children.filter((c) => c !== null && c !== undefined && c !== ""));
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
  if (!response.ok) {
    let detail = `Sunucu hatası (${response.status}).`;
    try {
      const body = await response.json();
      if (typeof body.detail === "string") detail = body.detail;
      else if (Array.isArray(body.detail)) detail = "Dört sekansın dördü de gerekli.";
    } catch { /* keep the generic message */ }
    throw Object.assign(new Error(detail), { status: response.status });
  }
  return response.status === 204 ? null : response.json();   // 204: deleted, no body
}

