// Run with:  node --test tests/js/*.mjs     (Node 22 or newer; the program itself needs no Node)
import { readFileSync } from "node:fs";
import assert from "node:assert/strict";
import { test } from "node:test";

import * as f from "../../frontend/format.js";

test("numbers use the Turkish comma and a real minus sign", () => {
  assert.equal(f.number(12.34), "12,3");
  assert.equal(f.signed(-1.25, 1).startsWith("−"), true);
  assert.equal(f.signed(0.04), "0,0");
  assert.equal(f.numberOr(null), "–");
  assert.equal(f.numberOr(undefined, 2), "–");
  assert.equal(f.numberOr(0), "0,0");
});

test("a tiny volume does not read as zero, like the PDF", () => {
  assert.equal(f.volumeText(0.02), "<0,1");
  assert.equal(f.volumeText(0.049), "<0,1");
  assert.equal(f.volumeText(0.051), "0,1");
  assert.equal(f.volumeText(0), "0,0");
  assert.equal(f.volumeText(21.84), "21,8");
  assert.equal(f.volumeText(undefined), "–");
});

test("dates do not shift with the time zone", () => {
  assert.equal(f.dateTr("2026-02-21"), "21.02.2026");
  assert.equal(f.dateTimeTr("2026-12-21T23:51:57"), "21.12.2026 23:51");
  assert.equal(f.dateTr(null), "");
  assert.equal(f.duration(59), "59 sn");
  assert.equal(f.duration(125), "2 dk 5 sn");
  assert.equal(f.duration(3720), "1 sa 2 dk");
});

test("percent text matches the backend wording", () => {
  assert.equal(f.percentText({ percent: -25.4, note: null }), "−%25");
  assert.equal(f.percentText({ percent: 0.2, note: null }), "%0");
  assert.equal(f.percentText({ percent: null, note: "yeni" }), "yeni");
  assert.equal(f.percentText({ percent: null, note: "yok" }), "—");
});

test("case labels", () => {
  const real = { patient: "Hasta 7", study_date: "2026-02-21", name: "Kontrol", created_at: "2026-03-01T10:00:00" };
  assert.equal(f.caseLabel(real), "Hasta 7 · 21.02.2026 · Kontrol");
  assert.equal(f.caseLabel({ ...real, patient: null, study_date: null }), "Kontrol · yükleme 01.03.2026 10:00");
  assert.equal(f.caseLabel({ ...real, sample: true, name: "ÖRNEK · çekim" }), "ÖRNEK · çekim · 21.02.2026");
});

test("a correction replaces the model's numbers", () => {
  const c = { analysis: { n: 1 }, summary: "model", correction: null };
  assert.equal(f.effectiveAnalysis(c).n, 1);
  const corrected = { ...c, correction: { analysis: { n: 2 }, summary: "düzeltme" } };
  assert.equal(f.effectiveAnalysis(corrected).n, 2);
  assert.equal(f.effectiveSummary(corrected), "düzeltme");
  assert.equal(f.isCorrected(c), false);
});

test("side, midline and foci, including old cases without the new fields", () => {
  assert.equal(f.sideText({ has_tumor: true, side: "left" }), "Sol");
  assert.equal(f.sideText({ has_tumor: true, side: null }), "Orta hatta");
  assert.equal(f.sideText({ has_tumor: true, side: "right", lesions: [1, 2] }), "Sağ (en büyük odak)");
  assert.equal(f.sideText({ has_tumor: true, side: "right", lesions: [1, 2], bilateral: true }), "Sağ, karşı tarafta da odak var");
  assert.equal(f.sideText({ has_tumor: false, side: null }), "–");
  assert.equal(f.midlineText({ has_tumor: true, crosses_midline: null }), "–");
  assert.equal(f.midlineText({ has_tumor: true, crosses_midline: false }), "Geçmiyor");
});

test("enhancing diameter: old case, no region, small region", () => {
  assert.equal(f.enhancingDiameter({}).text, "ölçülmedi");
  assert.equal(f.enhancingDiameter({ et_diameters_mm: null }).text, "bölge yok");
  const small = f.enhancingDiameter({ et_diameters_mm: { long: 12, short: 4, measurable: false } });
  assert.equal(small.text, "12 × 4 mm");
  assert.match(small.note, /10 mm/);
  assert.deepEqual(f.middleOf({ line_long_mm: [[0, 0, 5], [10, 4, 5]] }), [5, 2, 5]);
  assert.equal(f.middleOf({ long: 1 }), null);
});

test("the sample note keeps its first sentence visible", () => {
  assert.deepEqual(f.splitNote("ÖRNEK. Görüntü açık veridir: Task01 (B_1), CC BY-SA 4.0. Bu çekim."),
    ["Görüntü açık veridir: Task01 (B_1), CC BY-SA 4.0.", "Bu çekim."]);
  assert.deepEqual(f.splitNote("Tek cümle."), ["Tek cümle.", ""]);
  assert.deepEqual(f.splitNote(null), ["", ""]);
});

test("sequence from the file name, by the same table as the server", () => {
  const table = JSON.parse(readFileSync(new URL("../sequence_names.json", import.meta.url), "utf8")).names;
  for (const [name, sequence] of Object.entries(table)) assert.equal(f.sequenceFromName(name), sequence, name);
});

test("several files at once: nothing is overwritten or left out in silence", () => {
  const files = (...names) => names.map((name) => ({ name }));
  const good = f.matchFiles(files("a_t1.nii", "a_t1ce.nii", "a_t2.nii", "a_flair.nii", "a_seg.nii"));
  assert.deepEqual(Object.keys(good.files).sort(), ["flair", "t1", "t1ce", "t2"]);
  assert.match(good.message, /Maske.*a_seg\.nii/);
  const twice = f.matchFiles(files("ocak_t1.nii", "mart_t1.nii", "x.nii"));
  assert.deepEqual(twice.files, {});
  assert.match(twice.message, /ocak_t1\.nii, mart_t1\.nii/);
  assert.match(twice.message, /anlaşılamayan dosya: x\.nii/);
  assert.equal(f.matchFiles(files("a_t1.nii")).message, "");
});

test("progress steps follow the server's stage and never run ahead", () => {
  const states = (progress, raw) => f.stageSteps(progress, raw).map((s) => s.state).join(" ");
  assert.equal(states({ stage: "queued" }), "now later later later");
  assert.equal(states({ stage: "model" }), "done done now later");
  assert.equal(states(null), "now later later later");
  assert.equal(states({ stage: "bilinmeyen" }), "now later later later");
  assert.equal(states({ stage: "queued" }, true), "now later later later later later later");
  assert.equal(states({ stage: "align" }), "done done done now later later later");       // seen without being told
  assert.equal(states({ stage: "model" }, true), "done done done done done now later");
});

test("a step says which piece is being worked on, never more than there are", () => {
  const note = (progress) => f.stageSteps(progress, true).map((s) => s.note).join("");
  assert.equal(note({ stage: "align", done: 0, total: 3 }), "hazırlık 1/3");
  assert.equal(note({ stage: "align", done: 3, total: 3 }), "hazırlık 3/3");
  assert.equal(note({ stage: "brain", done: 0, total: 1 }), "");
  assert.equal(note({ stage: "align" }), "");
});

test("preparation table: reference, missing sequence, no quality", () => {
  const labels = { flair: "FLAIR", t1: "T1", t1ce: "T1ce", t2: "T2" };
  const rows = f.preparationRows({ reference_role: "t1ce", missing: ["t2"], roles: {
    flair: { registration_quality: 0.463, voxel_mm: [0.9, 0.9, 3], num_slices: 60 },
    t1: { registration_quality: null, voxel_mm: [], num_slices: null },
    t1ce: { registration_quality: null, voxel_mm: [1, 1, 1], num_slices: 192 },
  } }, labels);
  assert.deepEqual(rows, [
    { name: "FLAIR", slices: "60", voxel: "3,0 mm", fit: "0,46" },
    { name: "T1", slices: "–", voxel: "–", fit: "–" },
    { name: "T1ce", slices: "192", voxel: "1,0 mm", fit: "referans" },
    { name: "T2", slices: "–", voxel: "–", fit: "yok" },
  ]);
  assert.deepEqual(f.preparationRows(null, labels), []);
});

test("input warnings: each once, and a missing sequence is always said", () => {
  const thick = { code: "thick_slices", message: "FLAIR: kalın kesit." };
  const both = { warnings: [{ ...thick, level: "warn", source: "preparation" }], preparation: { warnings: [thick], missing: [] } };
  assert.equal(f.inputWarnings(both, {}).length, 1);
  assert.equal(f.inputWarnings(both, {})[0].level, "warn");                 // the server's own entry wins
  assert.match(f.inputWarnings({ preparation: { missing: ["t2"] } }, { t2: "T2" })[0].message, /^T2 yok/);
  assert.deepEqual(f.inputWarnings({ warnings: [] }, {}), []);
});

test("a case whose raw files are gone cannot be tried again", () => {
  assert.equal(f.canRetry({ shape: [] }), false);
  assert.equal(f.canRetry({ shape: [240, 240, 155] }), true);
  assert.equal(f.canRetry({ shape: [240, 240, 155], broken: true }), false);
  assert.equal(f.canRetry({}), true);
});

test("a note without a verdict counts as unsaved", () => {
  assert.equal(f.reviewDirty(null, null, ""), false);
  assert.equal(f.reviewDirty(null, null, "sınır geniş"), true);
  assert.equal(f.reviewDirty(null, "ok", ""), true);
  const saved = { verdict: "ok", note: "iyi" };
  assert.equal(f.reviewDirty(saved, "ok", " iyi "), false);
  assert.equal(f.reviewDirty(saved, "wrong", "iyi"), true);
  assert.equal(f.reviewDirty(saved, "ok", ""), true);
});

test("comparison order and candidates", () => {
  const c = (id, patient, study_date, status = "done") => ({ id, patient, study_date, status, created_at: "2026-01-01" });
  const [old, mid, late] = [c("a", "H1", "2026-01-01"), c("b", "H1", "2026-02-01"), c("d", "H1", "2026-03-01")];
  assert.deepEqual(f.orderPair(old, late), [old, late]);
  assert.deepEqual(f.orderPair(late, old), [old, late]);
  assert.deepEqual(f.orderPair(late, c("x", null, null))[0].id, "x");
  const other = c("e", "H2", "2026-05-01");
  const found = f.compareCandidates([late, old, other, mid, c("f", "H1", "2026-01-15", "failed")], late);
  assert.equal(found.earlier.id, "b");
  assert.deepEqual(found.samePatient.map((x) => x.id), ["b", "a"]);
  assert.deepEqual(found.rest.map((x) => x.id), ["e"]);
  assert.equal(f.compareCandidates([old, late], old).earlier, null);
  // Two unlabelled cases are not "the same patient".
  assert.equal(f.compareCandidates([c("p", null, "2026-01-01")], c("q", null, "2026-02-01")).samePatient.length, 0);
});

test("model chip is honest about missing, demo and unverified models", () => {
  assert.equal(f.modelChip({ available: false }).tone, "danger");
  assert.equal(f.modelChip({ available: true, is_demo: true }).tone, "danger");
  assert.equal(f.modelChip({ available: true, test_dice: null }).tone, "warn");
  const scored = { available: true, test_cases: 55, test_dice: { WT: 0.909, TC: 0.825, ET: 0.719 } };
  assert.equal(f.modelChip(scored).text, "Test Dice WT 0,91 · TC 0,83 · ET 0,72");
  assert.equal(f.modelChip({ ...scored, test_unverified: true }).tone, "warn");
  assert.match(f.modelChip({ ...scored, test_unverified: true }).text, /Doğrulanmamış/);
  assert.equal(f.hd95Text({ test_hd95: { WT: 4.25, TC: 6.5, ET: null } }), "WT 4,3 · TC 6,5 · ET yok");
  assert.equal(f.hd95Text({ test_hd95: null }), "");
});

test("axis tops are round and never below the data", () => {
  for (const [value, top] of [[29.27, 30], [5, 5], [0.2, 0.2], [0.032, 0.04], [100, 100], [101, 150], [0, 1]])
    assert.equal(f.niceCeil(value), top);
});

test("timeline geometry: true time scale, zero baseline, broken where the model changed", () => {
  const study = (study_date, WT, model_sha256) => ({ study_date, volumes_cm3: { WT, TC: 1, ET: 0 }, model_sha256 });
  const box = { width: 300, left: 40, right: 60, rowHeight: 40, rowGap: 20, top: 10 };
  const g = f.timelineGeometry([study("2026-01-01", 10, "a"), study("2026-01-11", 5, "a"), study("2026-02-10", 0, "b")], box);
  assert.deepEqual(g.x, [40, 90, 240]);            // 10 of 40 days = a quarter of the way
  assert.equal(g.rows[0].y[0], g.rows[0].top);     // 10 of 10
  assert.equal(g.rows[0].y[2], g.rows[0].bottom);  // 0 sits on the baseline
  assert.deepEqual(g.modelBreaks, [{ after: 1, x: 165 }]);
  // An unknown model is not a changed model.
  assert.equal(f.timelineGeometry([study("2026-01-01", 1, null), study("2026-01-02", 1, "b")], box).modelBreaks.length, 0);
  const sameDay = f.timelineGeometry([study("2026-01-01", 1, "a"), study("2026-01-01", 2, "a")], box);
  assert.deepEqual(sameDay.x, [140, 140]);
});

test("timeline axis: the printed top is the real top, never 0,0", () => {
  const study = (study_date, WT, TC, ET) => ({ study_date, volumes_cm3: { WT, TC, ET }, model_sha256: "a" });
  const g = f.timelineGeometry([study("2026-01-01", 20.5, 0.02, 0), study("2026-01-11", 14, 0.01, 0)],
    { width: 300, left: 40, right: 60, rowHeight: 40, rowGap: 20, top: 10 });
  assert.deepEqual(g.rows.map((r) => r.max), [30, 0.1, 1]);
  assert.deepEqual([30, 0.1, 0.15, 1.5, 1].map(f.tickText), ["30", "0,1", "0,15", "1,5", "1"]);
});

test("date labels never overlap and keep both ends", () => {
  assert.deepEqual(f.visibleLabels([0, 10, 20, 100, 200], 50), [0, 3, 4]);
  assert.deepEqual(f.visibleLabels([0, 60, 70, 200], 50, [2]), [0, 2, 3]);
  assert.deepEqual(f.visibleLabels([5], 50), [0]);
});

test("strip plot stacks equal values instead of hiding them", () => {
  const spots = f.stripOffsets([0, 0, 0, 1, 0.5], { width: 100, size: 5 });
  assert.deepEqual(spots.map((s) => s.level), [0, 1, -1, 0, 0]);
  assert.equal(spots[3].x, 100);
  assert.equal(new Set(spots.map((s) => `${s.x}/${s.level}`)).size, 5);
});

test("Turkish endings after a number", () => {
  for (const [n, end] of [[1, "i"], [2, "si"], [3, "ü"], [6, "sı"], [9, "u"], [10, "u"], [20, "si"], [40, "ı"], [55, "i"]])
    assert.equal(f.suffix(n), end);
});

test("comparing different or unlabelled patients is pointed out", () => {
  assert.equal(f.patientCaution({ patient: "H1" }, { patient: "H1" }), "");
  assert.match(f.patientCaution({ patient: "H1" }, { patient: "H2" }), /farklı/);
  assert.match(f.patientCaution({ patient: null }, { patient: null }), /eksik/);
});

test("the patient caution is said once: by the server, or here when the server does not", () => {
  const pair = { earlier: { patient: "H1" }, later: { patient: "H2" } };
  const small = { code: "small_change", message: "Küçük fark" };
  assert.deepEqual(f.cautionTexts({ ...pair, cautions: [small] }), [f.patientCaution(pair.earlier, pair.later), "Küçük fark"]);
  for (const code of ["patient_differs", "patient_unknown"])
    assert.deepEqual(f.cautionTexts({ ...pair, cautions: [{ code, message: "Sunucudan" }, small] }), ["Sunucudan", "Küçük fark"]);
  assert.equal(f.cautionTexts(pair).length, 1);                    // an old answer without the field
  assert.deepEqual(f.cautionTexts({ earlier: { patient: "H1" }, later: { patient: "H1" }, cautions: [] }), []);
});

test("only the made-up follow-up of the sample is artificial", async () => {
  const { isArtificial } = await import("../../frontend/format.js");
  const { readFile } = await import("node:fs/promises");
  const python = await readFile(new URL("../../backend/sample.py", import.meta.url), "utf-8");
  const names = /^NAMES = \("([^"]+)", "([^"]+)"\)$/m.exec(python).slice(1);
  assert.deepEqual(names.map((name) => isArtificial({ sample: true, name })), [false, true]);
  assert.equal(isArtificial({ sample: false, name: "yapay" }), false, "a name the user typed proves nothing");
  assert.equal(isArtificial(null), false);
});
