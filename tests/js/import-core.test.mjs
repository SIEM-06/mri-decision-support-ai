import assert from "node:assert/strict";
import { test } from "node:test";

import * as c from "../../frontend/import-core.js";

const file = (name, size = 10) => ({ name, size });

test("a hospital disc: images are kept, the viewer program and pages are not", () => {
  const disc = ["IM000001", "1.2.840.113619.2.55", "slice.dcm", "00001", "scan.ZIP", "t1.nii.gz", "image.ima",
    "DICOMDIR", "autorun.inf", "viewer.exe", "index.html", "logo.PNG", ".DS_Store", "Thumbs.db"].map((n) => file(n));
  const { files, skipped } = c.scanFiles([...disc, file("IM2", 0)]);
  assert.deepEqual(files.map((f) => f.name), ["IM000001", "1.2.840.113619.2.55", "slice.dcm", "00001", "scan.ZIP", "t1.nii.gz", "image.ima"]);
  assert.equal(skipped, 8);
  assert.equal(c.sizeOf(files), 70);
});

test("file sizes", () => {
  assert.equal(c.megabytes(2_500_000), "2,5 MB");
  assert.equal(c.megabytes(104_000_000), "104 MB");
  assert.equal(c.megabytes(1_200_000_000), "1,2 GB");
});

test("a guess is only taken over when the series exists and can be used", () => {
  const study = { series: [{ key: "a" }, { key: "b", problem: "3 kesit" }],
    guess: { flair: { key: "a", reason: "ad" }, t1: { key: "b" }, t1ce: { key: "yok" }, t2: null } };
  assert.deepEqual(c.guessedRoles(study), { flair: "a", t1: null, t1ce: null, t2: null });
  assert.deepEqual(c.guessedRoles({ series: [] }), { flair: null, t1: null, t1ce: null, t2: null });
});

test("one series never has two roles: they swap", () => {
  const roles = { flair: "a", t1: "b", t1ce: "c", t2: null };
  assert.deepEqual(c.assign(roles, "t1", "c"), { flair: "a", t1: "c", t1ce: "b", t2: null });
  assert.deepEqual(c.assign(roles, "t2", "a"), { flair: null, t1: "b", t1ce: "c", t2: "a" });
  assert.deepEqual(c.assign(roles, "t1", null), { flair: "a", t1: null, t1ce: "c", t2: null });
  assert.deepEqual(c.assign(roles, "flair", null), { flair: null, t1: "b", t1ce: "c", t2: null });
  assert.deepEqual(roles, { flair: "a", t1: "b", t1ce: "c", t2: null });          // the old one is left alone
});

test("what may be confirmed depends on the model", () => {
  const all = { flair: "a", t1: "b", t1ce: "c", t2: "d" }, noT2 = { ...all, t2: null };
  const none = { flair: null, t1: null, t1ce: null, t2: null };
  const strict = { available: true, supports_missing: false }, able = { available: true, supports_missing: true };
  assert.equal(c.mappingState(all, strict).ready, true);
  assert.equal(c.mappingState(noT2, strict).ready, false);
  assert.match(c.mappingState(noT2, strict).text, /T2/);
  assert.equal(c.mappingState(noT2, { available: true }).ready, false);           // a server that does not say: be strict
  assert.deepEqual([c.mappingState(noT2, able).ready, c.mappingState(noT2, able).tone], [true, "warn"]);
  assert.equal(c.mappingState(none, able).ready, false);
  assert.equal(c.mappingState(all, null).ready, false);
});

test("facts of a series, also when some are unknown", () => {
  assert.equal(c.seriesFacts({ plane: "axial", num_slices: 60, voxel_mm: [0.94, 0.94, 3], contrast_agent: true }),
    "aksiyel · 60 kesit · 0,9 × 0,9 × 3 mm · kontrast madde yazılı");
  assert.equal(c.seriesFacts({ plane: "oblik", num_slices: 3, voxel_mm: [0, 0, 0] }), "3 kesit");
});

test("dates for the date box", () => {
  assert.equal(c.isoDate("20080123"), "2008-01-23");
  assert.equal(c.isoDate("2008-01-23"), "2008-01-23");
  assert.equal(c.isoDate("2008"), "");
  assert.equal(c.isoDate(null), "");
});

test("two dates of prepared files with the same names are noticed before sending", () => {
  const four = ["flair", "t1", "t1ce", "t2"].map((s) => file(`${s}.nii.gz`));
  assert.deepEqual(c.repeatedNames(four), []);
  assert.deepEqual(c.repeatedNames([...four, file("T1.nii.gz"), file("t2.nii")]), ["T1.nii.gz"]);
  assert.deepEqual(c.repeatedNames([file("IM0001"), file("IM0001"), file("a.dcm"), file("a.dcm")]), [], "DICOM names may repeat");
  const inside = (path) => ({ ...file(path.split("/").pop()), webkitRelativePath: path });
  assert.deepEqual(c.repeatedNames([inside("p/ocak/t1.nii.gz"), inside("p/mart/t1.nii.gz")]), [], "the folder tells them apart");
});
