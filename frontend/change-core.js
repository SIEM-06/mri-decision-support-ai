// The change map without any screen: classes, sentences, bars, slice profile. Tested in tests/js.
//
// The colours are apart from the tumour layers and from each other for colour-blind people too (smallest distance
// between any two: 12 in OKLab x100, protan, deutan and tritan simulated). Colour is never the only sign:
// "küçülen" is always striped with a dashed edge, "büyüyen" always solid, "kalan" always pale.

import { REGIONS, REGION_NAME, number, volumeText } from "./format.js";

export const STAYED = 1, GROWN = 2, GONE = 3;
export const CHANGE_LAYERS = [
  { value: GONE, key: "shrunk_cm3", name: "Küçülen", about: "Önceki çekimde işaretli, sonrakinde değil", rgb: [76, 141, 255], hatch: true },
  { value: STAYED, key: "stable_cm3", name: "Kalan", about: "İki çekimde de tümör olarak işaretli", rgb: [174, 184, 194], strength: 0.35 },
  { value: GROWN, key: "grown_cm3", name: "Büyüyen", about: "Yalnızca sonraki çekimde işaretli: büyüyen kenar ya da yeni odak", rgb: [255, 201, 60] },
];
// The outline of the earlier tumour, drawn on the earlier scan.
export const EARLIER_LAYERS = [{ value: 1, name: "Önceki tümör sınırı", rgb: [236, 239, 239] }];

// The files the server makes, and what they are called on screen. There is no map of the core alone.
export const MAPS = { WT: { file: "change", name: "Tüm tümör" }, ET: { file: "change_et", name: "Kontrast tutan" } };

// Same limits as src/change/change.py.
export const MIN_QUALITY = 0.38, GOOD_QUALITY = 0.5;

export const earlierMask = (labels) => labels.map((v) => (v === STAYED || v === GONE ? 1 : 0));

// Area per axial slice of each class (cm²), and the slice where most changed (null: nothing changed).
export function changeProfile(labels, dims, spacing) {
  const page = dims[0] * dims[1], cm2 = (spacing[0] * spacing[1]) / 100;
  const areas = { [STAYED]: [], [GROWN]: [], [GONE]: [] };
  let peak = null, most = 0;
  for (let z = 0; z < dims[2]; z++) {
    const count = [0, 0, 0, 0];
    for (let i = z * page, end = i + page; i < end; i++) count[labels[i]]++;
    for (const label of [STAYED, GROWN, GONE]) areas[label].push(count[label] * cm2);
    if (count[GROWN] + count[GONE] > most) { most = count[GROWN] + count[GONE]; peak = z; }
  }
  return { areas, peak };
}

// The middle of the changed voxels on a slice, moved to the nearest changed voxel: [x, y] or null.
export function changedPoint(labels, dims, z) {
  const page = dims[0] * dims[1], found = [];
  for (let at = 0; at < page; at++) if (labels[z * page + at] >= GROWN) found.push([at % dims[0], Math.floor(at / dims[0])]);
  if (!found.length) return null;
  const middle = [0, 1].map((k) => found.reduce((sum, p) => sum + p[k], 0) / found.length);
  const away = (p) => (p[0] - middle[0]) ** 2 + (p[1] - middle[1]) ** 2;
  return found.reduce((best, p) => (away(p) < away(best) ? p : best));
}

const NEAR = 1.25;              // our choice of wording, not a measured limit

// One region in words: { below, near, title, text }. ``below``: the difference is within the uncertainty of the edge,
// and that must be the first thing people read.
export function changeSentence(result, region) {
  const r = result?.regions?.[region], limit = result?.boundary_uncertainty_cm3?.[region];
  if (!r) return { below: false, title: "", text: "" };
  const name = REGION_NAME[region];
  if (!(r.earlier_cm3 > 0) && !(r.later_cm3 > 0))
    return { below: false, title: `${name}: iki çekimde de işaretli bölge yok.`, text: "" };
  // Barely above the limit is not a clear difference; without this the headline would sound surer than it is.
  const near = Math.max(r.grown_cm3, r.shrunk_cm3) < limit * NEAR;
  const total = `Önceki ${volumeText(r.earlier_cm3)} cm³, sonraki ${volumeText(r.later_cm3)} cm³.`;
  if (r.below_uncertainty) {
    return { below: true, title: `${name}: fark, ölçüm belirsizliğinin altında.`,
      text: `Büyüyen ${volumeText(r.grown_cm3)}, küçülen ${volumeText(r.shrunk_cm3)} cm³; belirsizlik ${volumeText(limit)} cm³. ` +
        "Bu kadar fark, hiç değişmemiş bir tümörde de çıkabilir. “Değişmedi” demek de değildir." };
  }
  return { below: false, near, title: `${name}: ${volumeText(r.grown_cm3)} cm³ büyüyen, ${volumeText(r.shrunk_cm3)} cm³ küçülen kısım.`,
    text: `${total} Kenar belirsizliği ${volumeText(limit)} cm³${near ? "; fark bunun ancak biraz üstünde, kesin sayma" : ""}.` };
}

// Bars on one shared scale: [{ region, name, below, limit, parts: [{ layer, cm3, share }] }]. Read from the left,
// "küçülen + kalan" is the earlier tumour and "kalan + büyüyen" the later one.
export function changeBars(result) {
  if (!result?.regions) return [];
  const rows = REGIONS.filter((region) => result.regions[region]).map((region) => {
    const r = result.regions[region];
    return { region, name: REGION_NAME[region], below: Boolean(r.below_uncertainty), limit: result.boundary_uncertainty_cm3?.[region],
      parts: [GONE, STAYED, GROWN].map((value) => {
        const layer = CHANGE_LAYERS.find((l) => l.value === value);
        return { layer, cm3: r[layer.key] ?? 0 };
      }) };
  });
  const longest = Math.max(...rows.map((row) => row.parts.reduce((sum, p) => sum + p.cm3, 0)), 0);
  for (const row of rows) for (const part of row.parts) part.share = longest ? part.cm3 / longest : 0;
  return rows;
}

export function alignmentText(registration) {
  if (!Number.isFinite(registration?.quality)) return "";
  const q = registration.quality;
  return `Hizalama uyumu ${number(q, 2)}${q < GOOD_QUALITY ? " (zayıf)" : ""} · dönme ${number(registration.rotation_deg, 1)}° · kayma ${number(registration.shift_mm, 1)} mm`;
}

// Why there is no map, from whichever field the server filled.
export const refusalText = (change) =>
  change?.error || change?.result?.reason?.message || "Sebep kaydedilmedi.";

// Messages already said by the headline need not be repeated in the list of warnings.
export const otherWarnings = (result) => (result?.warnings ?? []).filter((w) => w.code !== "below_uncertainty");

// Which sequence the two aligned pictures are. The server says it; otherwise the first one both cases have.
export function mapSequence(change, earlier, later) {
  const said = change?.result?.reference_role;
  if (said) return said;
  const missing = [...(earlier?.preparation?.missing ?? []), ...(later?.preparation?.missing ?? [])];
  return ["t1ce", "t1", "flair", "t2"].find((s) => !missing.includes(s)) ?? "t1ce";
}

