// Pure helpers: numbers and dates as text, small decisions, chart geometry.
// Nothing here touches the page or the network, so tests/js can run it with plain Node.

export const REGIONS = ["WT", "TC", "ET"];
export const REGION_NAME = { WT: "Tüm tümör", TC: "Çekirdek", ET: "Kontrast tutan" };
export const VERDICT_NAME = { ok: "Uygun", partial: "Kısmen", wrong: "Hatalı" };

// ---- numbers and dates -----------------------------------------------------
export const number = (value, digits = 1) =>
  value.toLocaleString("tr-TR", { minimumFractionDigits: digits, maximumFractionDigits: digits });

// Same, but "–" for a value that does not exist. A missing number must never look like 0.
export const numberOr = (value, digits = 1) => (Number.isFinite(value) ? number(value, digits) : "–");

// Volume in cm³. A tiny but real volume must not read as zero. Same rule as _volume in backend/report.py.
export const volumeText = (value) => (value > 0 && value < 0.05 ? "<0,1" : numberOr(value));

// +1,2 / −1,2 with a real minus sign, like the PDF.
export function signed(value, digits = 1) {
  const text = number(Math.abs(value), digits);
  if (Number(Math.abs(value).toFixed(digits)) === 0) return text;
  return (value > 0 ? "+" : "−") + text;
}

// "2026-02-21" -> "21.02.2026". Split by hand: new Date("2026-02-21") is UTC midnight
// and can show the previous day in some time zones.
export const dateTr = (iso) => (iso ? iso.slice(0, 10).split("-").reverse().join(".") : "");

// "2026-12-21T23:51:57" -> "21.12.2026 23:51"
export const dateTimeTr = (iso) => (iso ? `${dateTr(iso)} ${iso.slice(11, 16)}` : "");

export function duration(seconds) {
  const s = Math.max(0, Math.round(seconds));
  if (s < 60) return `${s} sn`;
  if (s < 3600) return `${Math.floor(s / 60)} dk ${s % 60} sn`;
  return `${Math.floor(s / 3600)} sa ${Math.floor((s % 3600) / 60)} dk`;
}

// Percent change of one region. Same wording as backend/compare.py percent_text.
export function percentText(v) {
  if (v.percent === null) return v.note === "yeni" ? "yeni" : "—";
  const size = number(Math.abs(v.percent), 0);      // rounds halves away from zero, like the PDF
  return `${size === "0" ? "" : v.percent > 0 ? "+" : "−"}%${size}`;
}

// "55 hastanın 6'sı", "9'u", "3'ü": the Turkish ending follows how the number is read.
export function suffix(n) {
  const ones = ["", "i", "si", "ü", "ü", "i", "sı", "si", "i", "u"], tens = ["", "u", "si", "u", "ı", "si", "ı", "i", "i", "ı"];
  return n % 10 ? ones[n % 10] : n % 100 ? tens[(n % 100) / 10] : "ü";
}

export const sizeText = (d) => (d ? `${number(d.long, 0)} × ${number(d.short, 0)} mm` : "–");
export const sliceText = (d) => (d ? `${d.slice_index + 1}/${d.num_slices}` : "");

// ---- cases -------------------------------------------------------------------
// "Hasta 7 · 21.02.2026 · Kontrol". Without a study date, the upload time stands in.
export function caseLabel(item) {
  const date = dateTr(item.study_date);
  // A sample's patient label repeats its name, so it is left out; "ÖRNEK" comes first.
  if (item.sample) return [item.name, date].filter(Boolean).join(" · ");
  return [item.patient, date, item.name, !date && `yükleme ${dateTimeTr(item.created_at)}`].filter(Boolean).join(" · ");
}

// The bundled follow-up is made by the computer (backend/sample.py puts it in the name). Wherever a difference is
// shown, that has to stand beside it.
export const isArtificial = (item) => Boolean(item?.sample) && /yapay/i.test(item.name ?? "");

// Which numbers count: the radiologist's correction if there is one. Same rule as backend/effective.py.
export const isCorrected = (c) => Boolean(c?.correction?.analysis);
export const effectiveAnalysis = (c) => (isCorrected(c) ? c.correction.analysis : c?.analysis);
export const effectiveSummary = (c) => (isCorrected(c) && c.correction.summary) || c?.summary || "";

// Side of the largest focus. null on a case with a tumour means "on the midline"; no focus: nothing to say.
export function sideText(analysis) {
  if (!analysis?.has_tumor) return "–";
  const side = { left: "Sol", right: "Sağ" }[analysis.side] ?? "Orta hatta";
  if (analysis.bilateral) return `${side}, karşı tarafta da odak var`;
  return (analysis.lesions?.length ?? 1) > 1 ? `${side} (en büyük odak)` : side;
}

export function midlineText(analysis) {
  if (!analysis?.has_tumor || analysis.crosses_midline == null) return "–";
  return analysis.crosses_midline ? "Geçiyor" : "Geçmiyor";
}

// What to say about the enhancing diameter: {text, note, d}. Old cases never measured it.
export function enhancingDiameter(analysis) {
  if (!("et_diameters_mm" in analysis)) return { text: "ölçülmedi", note: "Bu vaka eski sürümle analiz edildi.", d: null };
  const d = analysis.et_diameters_mm;
  if (!d) return { text: "bölge yok", note: "", d: null };
  return { text: sizeText(d), note: d.measurable ? "" : "İki çaptan en az biri 10 mm'den kısa.", d };
}

// Middle of the measured line: a point on the right slice, inside the measured area.
export function middleOf(d) {
  const line = d?.line_long_mm;
  return line ? line[0].map((v, axis) => (v + line[1][axis]) / 2) : null;
}

export function speckText(specks) {
  if (!specks?.count) return "";
  const volume = specks.volume_cm3 < 0.05 ? "0,1 cm³'ten az" : `${number(specks.volume_cm3)} cm³`;
  return `Ayrıca ${specks.count} çok küçük parça var (toplam ${volume}). Tüm tümör hacmine dahildir, odak sayılmaz.`;
}

// "ÖRNEK. A. B. C." -> ["A.", "B. C."]: the first sentence is always shown, the rest on request.
export function splitNote(note) {
  const text = (note ?? "").replace(/^ÖRNEK\.\s*/, "");
  const end = text.search(/\.\s+(?=[A-ZÇĞİÖŞÜ])/);
  return end < 0 ? [text, ""] : [text.slice(0, end + 1), text.slice(end + 1).trim()];
}

// ---- upload ---------------------------------------------------------------------
// Which sequence a file is, from its name: "..._t1ce.nii.gz" -> "t1ce"; null when it says none or two.
// The same rules as role_from_name in src/prep/series.py; tests/sequence_names.json checks both.
const FOLD = { ı: "i", ğ: "g", ü: "u", ş: "s", ö: "o", ç: "c", İ: "I", Ğ: "G", Ü: "U", Ş: "S", Ö: "O", Ç: "C" };
const NOT_A_SCAN_NAME = /\b(seg\w*|\w*mask(?!ed)\w*|label\w*|star|gre|ffe|swi|swan|adc|dwi|map|perf\w*|subtr\w*|cikarma)\b/;
const BEFORE = new RegExp(
  "\\b((pre|non|without|w ?o|no|un)[ -]?(iv )?(contrast\\w*|gd|gad\\w*|enhanced|kontrast)|pre|without|w ?o|"
  + "kontrastsiz|kontrast oncesi|oncesi|nativ|native|kontrast\\w* (yok\\w*|degil|verilme\\w*|almadan))\\b|"
  + "\\b(c|ce|gd|k|km)(-(?!\\w)| -$)", "g");
const AFTER = new RegExp(
  "\\b(post\\w*|gd|gad\\w*|ce|km|ikm|ivkm|kontrastli|sonrasi|sonra|contrast|enhanced|kontrast)\\b|"
  + "\\+ ?(c|gd|k|km)\\b|\\b[ck] ?\\+|\\bt1 (w )?c\\b");

export function sequenceFromName(fileName) {
  const text = fileName.normalize("NFC").replace(/[ığüşöçİĞÜŞÖÇ]/g, (letter) => FOLD[letter])
    .replace(/\.nii(\.gz)?$/i, "")
    .replace(/([a-z])(T[12])/g, "$1 $2").toLowerCase()          // "SagT1" -> "sag t1"
    .replace(/[_/:.,()[\]\s]+|-(?=\w)/g, " ")                   // "c-" keeps its minus: without contrast
    .replace(/\b(t[12])(?=[a-z])/g, "$1 ")                      // "t1ce" -> "t1 ce", "t2f" -> "t2 f"
    .replace(/\b(pre|post)[ -]?op\w*/g, " ");
  if (NOT_A_SCAN_NAME.test(text)) return null;
  const t1 = /\bt1(?!\d)|mp ?rage|bravo|\bspgr\b|\bvibe\b|\btfl\b|\bfspgr\b/.test(text);
  const t2 = /\bt2(?!\d)/.test(text), flair = /flair|dark ?fluid|\btirm\b|\bt2 f\b/.test(text);
  if (flair && !/\bt1(?!\d)/.test(text)) return "flair";
  if (!t1) return t2 ? "t2" : null;
  if (t2) return null;
  const rest = text.replace(BEFORE, " ");
  const before = rest !== text, after = AFTER.test(rest);
  if (before && after) return null;
  return after ? "t1ce" : "t1";
}

// Several files chosen at once -> { files: {flair: file, ...}, message }. Two files for one sequence are not guessed
// between, and nothing that was left out goes unmentioned.
export function matchFiles(files) {
  const found = {}, unknown = [], masks = [];
  for (const file of files) {
    const sequence = sequenceFromName(file.name);
    if (sequence) (found[sequence] ??= []).push(file);
    // An expert mask (..._seg.nii) is not an input; BraTS folders contain one.
    else (/seg|mask/i.test(file.name) ? masks : unknown).push(file.name);
  }
  const twice = Object.values(found).filter((group) => group.length > 1).flat().map((file) => file.name);
  const message = [
    twice.length && `Aynı sekans gibi görünen birden çok dosya var: ${twice.join(", ")}. Doğru olanı aşağıdan elle seç.`,
    unknown.length && `Sekansı adından anlaşılamayan dosya: ${unknown.join(", ")}. Aşağıdan elle seç.`,
    masks.length && `Maske olduğu için alınmadı: ${masks.join(", ")}.`,
  ].filter(Boolean).join(" ");
  const single = Object.entries(found).filter(([, group]) => group.length === 1).map(([sequence, [file]]) => [sequence, file]);
  return { files: Object.fromEntries(single), message };
}

// ---- progress ----------------------------------------------------------------------
// [stage of the server, while it runs, when it is done]
const STAGES = [
  ["queued", "Sırada bekliyor", "Sıraya alındı"],
  ["import", "Kesitler okunuyor", "Kesitler okundu"],
  ["brain", "Beyin kafatasından ayrılıyor", "Beyin ayrıldı"],
  ["align", "Sekanslar üst üste hizalanıyor", "Sekanslar hizalandı"],
  ["prepare", "Görüntüler denetleniyor", "Görüntüler denetlendi"],
  ["model", "Tümör bölgeleri çiziliyor", "Tümör bölgeleri çizildi"],
  ["measure", "Ölçülüyor", "Ölçüldü"],
];
const RAW_STAGES = ["import", "brain", "align"];       // only for scans straight from the hospital

export const isRawStage = (stage) => RAW_STAGES.includes(stage);

// [{name, state: "done" | "now" | "later", note}] from what the server says. Unknown stage: guess nothing past
// "queued". ``raw``: the case comes from a hospital scan, so it is prepared first.
export function stageSteps(progress, raw = false) {
  const { stage, done, total } = progress ?? {};
  const stages = STAGES.filter(([key]) => raw || isRawStage(stage) || !isRawStage(key));
  const at = Math.max(0, stages.findIndex(([key]) => key === (stage ?? "queued")));
  // The server counts the finished pieces of the whole preparation; people count the one being worked on.
  const note = total > 1 && Number.isFinite(done) ? `hazırlık ${Math.min(done + 1, total)}/${total}` : "";
  return stages.map(([, doing, finished], i) => ({
    name: i < at ? finished : doing, state: i < at ? "done" : i === at ? "now" : "later", note: i === at ? note : "",
  }));
}

// ---- preparation ------------------------------------------------------------------------
// Rows of the "Hazırlık" table: how each sequence arrived and how well it lies on the reference.
export function preparationRows(preparation, labels) {
  const roles = preparation?.roles ?? {};
  return Object.keys(labels).filter((role) => roles[role] || preparation?.missing?.includes(role)).map((role) => {
    const r = roles[role];
    if (!r) return { name: labels[role], slices: "–", voxel: "–", fit: "yok" };
    const isReference = role === preparation.reference_role;
    return {
      name: labels[role],
      slices: Number.isFinite(r.num_slices) ? String(r.num_slices) : "–",
      voxel: r.voxel_mm?.length ? `${number(Math.max(...r.voxel_mm))} mm` : "–",
      fit: isReference ? "referans" : numberOr(r.registration_quality, 2),
    };
  });
}

// The amber block of the panel. The server puts the remarks of the preparation among the case's warnings; whatever
// is not there is added, each message once. That a sequence is missing is always said.
export function inputWarnings(current, labels) {
  const { warnings = [], missing = [] } = current.preparation ?? {};
  const all = [...(current.warnings ?? []), ...warnings];
  if (missing.length && !all.some((w) => w.code === "missing_sequence"))
    all.push({ code: "missing_sequence", message: `${missing.map((r) => labels[r] ?? r).join(", ")} yok; model öteki sekanslarla çizdi. Çizim daha az güvenilir olabilir.` });
  return all.filter((w, i) => all.findIndex((other) => other.message === w.message) === i);
}

// A case from raw files that was never prepared has no images (``shape`` is empty), and its raw files are deleted.
export const canRetry = (current) => !current.broken && current.shape?.length !== 0;

// ---- review --------------------------------------------------------------------------
// A note without a verdict cannot be saved by the server, but it is still the user's work: it counts as unsaved.
export function reviewDirty(saved, verdict, note) {
  return (saved?.verdict ?? null) !== (verdict ?? null) || (saved?.note ?? "").trim() !== (note ?? "").trim();
}

// ---- comparison ------------------------------------------------------------------------
// Which case is the earlier one. Same rule as backend/compare.py order_pair, so the
// screen and the PDF agree: both dates known -> dates decide; else the other case is earlier.
export function orderPair(current, other) {
  if (current.study_date && other.study_date && current.study_date < other.study_date) return [current, other];
  return [other, current];
}

// Finished cases other than the open one: same patient first, newest study first.
export function compareCandidates(cases, current) {
  const byDate = (a, b) =>
    (b.study_date ?? "").localeCompare(a.study_date ?? "") || b.created_at.localeCompare(a.created_at);
  const others = cases.filter((c) => c.id !== current.id && c.status === "done").sort(byDate);
  const samePatient = current.patient ? others.filter((c) => c.patient === current.patient) : [];
  // The most recent study of this patient that is older than the open one, if any.
  const earlier = samePatient.find((c) => c.study_date && current.study_date && c.study_date < current.study_date) ?? null;
  return { samePatient, rest: others.filter((c) => !samePatient.includes(c)), earlier };
}

// Nothing stops the user from comparing two different people, so say it when the labels do not match.
export function patientCaution(a, b) {
  if (a.patient && b.patient) return a.patient === b.patient ? "" : "Hasta etiketleri farklı. Çekimler aynı hastaya ait olmayabilir.";
  return "Hasta etiketi eksik. Çekimlerin aynı hastaya ait olduğunu kontrol et.";
}

// Everything to be careful about. The server says it when the patient labels differ or are missing; the check
// here only fills in for a server that does not.
export function cautionTexts({ earlier, later, cautions = [] }) {
  const told = cautions.some((c) => ["patient_differs", "patient_unknown"].includes(c.code));
  return [told ? "" : patientCaution(earlier, later), ...cautions.map((c) => c.message)].filter(Boolean);
}

// ---- model --------------------------------------------------------------------------------
// Mean HD95 on the test patients, e.g. "WT 4,3 · TC 6,5 · ET yok", or "" when the summary has
// none (older summaries, or HD95 undefined in every case). Same rule as backend/report.py hd95_line.
export function hd95Text(model) {
  const h = model?.test_hd95;
  if (!h || REGIONS.every((r) => h[r] == null)) return "";
  return REGIONS.map((r) => `${r} ${h[r] == null ? "yok" : number(h[r])}`).join(" · ");
}

// The chip in the top bar: {text, tone, title}. No "good" colour: a test score is not a safety signal.
export function modelChip(model) {
  if (!model?.available) {
    return { text: model?.problem ? "Model okunamıyor" : "Model yok", tone: "danger",
      title: model?.problem ?? "models/ klasörüne best_model.pt koy ya da python -m backend.make_demo çalıştır." };
  }
  if (model.is_demo) {
    return { text: "Demo model · sahte veri", tone: "danger", title: "Bu model gerçek hasta verisiyle eğitilmedi." };
  }
  if (!model.test_dice) {
    return { text: "Model test edilmedi", tone: "warn", title: "Bu model dosyası için kayıtlı test sonucu yok." };
  }
  const dice = REGIONS.map((r) => `${r} ${numberOr(model.test_dice[r], 2)}`).join(" · ");
  if (model.test_unverified) {
    return { text: `Doğrulanmamış test · ${dice}`, tone: "warn",
      title: "Bu puanların bu model dosyasıyla ölçüldüğü doğrulanamadı." };
  }
  const hd95 = hd95Text(model);
  return { text: `Test Dice ${dice}`, tone: "", title:
    `${model.test_cases ?? "?"} test hastasında ortalama Dice. Grup sonucu, bu hastanın güveni değildir.` +
    (hd95 ? `\nOrtalama HD95 (mm): ${hd95}` : "") };
}

// ---- charts ----------------------------------------------------------------------------------
// The smallest "round" number that is not below ``value``: the top of an axis.
export function niceCeil(value) {
  if (!(value > 0)) return 1;
  const power = 10 ** Math.floor(Math.log10(value));
  // 1e-9: 0.2 / 0.1 must not become 2.0000000000000004 and jump to the next step.
  const step = [1, 1.5, 2, 3, 4, 5, 6, 8, 10].find((s) => s >= value / power - 1e-9);
  return Number((step * power).toPrecision(2));
}

const dayNumber = (iso) => Date.UTC(...iso.split("-").map((part, i) => Number(part) - (i === 1 ? 1 : 0))) / 86_400_000;

// Same weights in both studies? null: one of them has no record of its model.
export const sameModel = (a, b) => (a.model_sha256 && b.model_sha256 ? a.model_sha256 === b.model_sha256 : null);

// Where everything goes in the timeline: one small plot per region, sharing the time axis. Each has its own
// scale from 0, because the enhancing part is often ten times smaller than the whole tumour.
export function timelineGeometry(studies, { width, left, right, rowHeight, rowGap, top }) {
  const days = studies.map((s) => dayNumber(s.study_date));
  const first = Math.min(...days), span = Math.max(...days) - first;
  const plot = width - left - right;
  // All on one day (or a single study): in the middle, there is no time to spread them over.
  const x = days.map((d) => left + (span ? ((d - first) / span) * plot : plot / 2));
  const rows = REGIONS.map((region, row) => {
    const largest = Math.max(...studies.map((s) => s.volumes_cm3[region]));
    const max = niceCeil(largest > 0 ? Math.max(largest, 0.1) : 0);     // no scale finer than the numbers we print
    const bottom = top + row * (rowHeight + rowGap) + rowHeight;
    return { region, max, top: bottom - rowHeight, bottom,
      y: studies.map((s) => bottom - (s.volumes_cm3[region] / max) * rowHeight) };
  });
  // Between which studies the model changed. The line is broken there: the two sides are not like for like.
  const modelBreaks = studies.slice(1).flatMap((s, i) =>
    (sameModel(studies[i], s) === false ? [{ after: i, x: (x[i] + x[i + 1]) / 2 }] : []));
  return { x, rows, modelBreaks, bottom: rows.at(-1).bottom };
}

// The top of an axis exactly as it is: 20, 1,5, 0,15.
export const tickText = (value) => number(value, String(value).split(".")[1]?.length ?? 0);

// Which date labels fit under the axis: the ends and the open study first, then others while there is room.
export function visibleLabels(x, labelWidth, important = []) {
  const shown = [];
  for (const i of [0, x.length - 1, ...important, ...x.keys()]) {
    if (i < 0 || shown.includes(i)) continue;
    if (shown.every((j) => Math.abs(x[i] - x[j]) >= labelWidth)) shown.push(i);
  }
  return shown.sort((a, b) => a - b);
}

// Strip plot: points with (nearly) the same value are stacked up and down so all 55 stay countable.
export function stripOffsets(values, { width, size }) {
  const placed = [];
  return values.map((value) => {
    const x = Math.min(1, Math.max(0, value)) * width;
    // 0, 1, -1, 2, -2 …: the first level where no earlier dot is closer than one dot width.
    for (let n = 0; ; n++) {
      const level = n % 2 ? (n + 1) / 2 : -n / 2;
      if (placed.every((p) => p.level !== level || Math.abs(p.x - x) >= size)) {
        placed.push({ x, level });
        return { x, level: level || 0 };        // || 0: turn -0 into 0
      }
    }
  });
}
