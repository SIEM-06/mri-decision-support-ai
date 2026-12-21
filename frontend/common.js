// Shared state, formatting helpers and the API client. Imported by app.js and viewer.js.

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
  pollTimer: null,
  loadToken: 0,           // guards against a slow volume load finishing after a newer one
};

export const number = (value, digits = 1) =>
  value.toLocaleString("tr-TR", { minimumFractionDigits: digits, maximumFractionDigits: digits });

// "2026-02-21" -> "21.02.2026". Split by hand: new Date("2026-02-21") is UTC midnight
// and can show the previous day in some time zones.
export const dateTr = (iso) => (iso ? iso.split("-").reverse().join(".") : "");

// +1,2 / −1,2 with a real minus sign, like the PDF.
export function signed(value, digits = 1) {
  const text = number(Math.abs(value), digits);
  if (Number(Math.abs(value).toFixed(digits)) === 0) return text;
  return (value > 0 ? "+" : "−") + text;
}

// ---- api -----------------------------------------------------------------
export async function api(path, options = {}) {
  let response;
  try {
    response = await fetch(path, options);
  } catch {
    throw new Error("Sunucuya ulaşılamıyor. `python -m backend` çalışıyor mu?");
  }
  if (!response.ok) {
    let detail = `Sunucu hatası (${response.status}).`;
    try {
      const body = await response.json();
      if (typeof body.detail === "string") detail = body.detail;
      else if (Array.isArray(body.detail)) detail = "Dört sekansın dördü de gerekli.";
    } catch { /* keep the generic message */ }
    throw new Error(detail);
  }
  return response.status === 204 ? null : response.json();   // 204: deleted, no body
}

