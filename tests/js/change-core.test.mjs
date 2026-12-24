import assert from "node:assert/strict";
import { test } from "node:test";

import * as c from "../../frontend/change-core.js";

const region = (earlier, later, grown, shrunk, below = false) => ({ earlier_cm3: earlier, later_cm3: later, grown_cm3: grown,
  shrunk_cm3: shrunk, stable_cm3: earlier - shrunk, below_uncertainty: below });
const result = {
  registration: { ok: true, quality: 0.62, rotation_deg: 3.24, shift_mm: 5 },
  regions: { WT: region(20, 26, 8, 2), TC: region(10, 10, 1, 1, true), ET: region(0, 0, 0, 0, true) },
  boundary_uncertainty_cm3: { WT: 4, TC: 2.5, ET: 0 },
};

test("the class numbers are those of the map files", async () => {
  const { readFile } = await import("node:fs/promises");
  const python = await readFile(new URL("../../src/change/change.py", import.meta.url), "utf-8");
  assert.deepEqual([c.STAYED, c.GROWN, c.GONE], [1, 2, 3]);
  const number = (name) => Number(new RegExp(`^${name} = ([\\d.]+)`, "m").exec(python)?.[1]);
  assert.ok(/^STAYED, NEW, GONE = 1, 2, 3$/m.test(python), "classes in change.py");
  assert.deepEqual([number("MIN_QUALITY"), number("GOOD_QUALITY")], [c.MIN_QUALITY, c.GOOD_QUALITY]);
});

test("the earlier tumour is what stayed and what went", () => {
  assert.deepEqual([...c.earlierMask(Uint8Array.of(0, 1, 2, 3))], [0, 1, 0, 1]);
});

test("the slice with the most change, and a changed point on it", () => {
  const dims = [3, 2, 3], labels = new Uint8Array(18);
  labels.fill(1, 0, 6);                                  // slice 0: only unchanged tumour
  labels[6 + 1] = 2;                                     // slice 1: one
  labels[12] = 2; labels[12 + 5] = 3;                    // slice 2: two, in opposite corners
  const { areas, peak } = c.changeProfile(labels, dims, [10, 10, 1]);
  assert.equal(peak, 2);
  assert.deepEqual(areas[c.STAYED], [6, 0, 0]);
  assert.deepEqual(areas[c.GROWN], [0, 1, 1]);
  assert.deepEqual(areas[c.GONE], [0, 0, 1]);
  assert.deepEqual(c.changedPoint(labels, dims, 1), [1, 0]);
  assert.ok([[0, 0], [2, 1]].some((p) => p.join() === c.changedPoint(labels, dims, 2).join()), "never the empty middle");
  assert.equal(c.changedPoint(labels, dims, 0), null);
  assert.equal(c.changeProfile(new Uint8Array(18), dims, [1, 1, 1]).peak, null);
});

test("a difference within the uncertainty is said first and never as 'no change'", () => {
  const { below, title, text } = c.changeSentence(result, "TC");
  assert.equal(below, true);
  assert.match(title, /belirsizliğinin altında/);
  assert.match(text, /2,5 cm³/);
  assert.match(text, /“Değişmedi” demek de değildir/);
});

test("a clear difference gives both volumes; nothing marked is not a change", () => {
  const clear = c.changeSentence(result, "WT");
  assert.equal(clear.below, false);
  assert.match(clear.title, /8,0 cm³ büyüyen, 2,0 cm³ küçülen/);
  assert.match(clear.text, /Önceki 20,0 cm³, sonraki 26,0 cm³/);
  assert.match(c.changeSentence(result, "ET").title, /işaretli bölge yok/);
  assert.equal(c.changeSentence(null, "WT").title, "");
});

test("bars share one scale and add up", () => {
  const [wt, tc] = c.changeBars(result);
  assert.deepEqual(wt.parts.map((p) => p.layer.value), [c.GONE, c.STAYED, c.GROWN]);
  assert.ok(Math.abs(wt.parts.reduce((s, p) => s + p.share, 0) - 1) < 1e-9);       // 2 + 18 + 8 = 28 is the longest
  assert.ok(Math.abs(tc.parts.reduce((s, p) => s + p.share, 0) - 11 / 28) < 1e-9);
  assert.deepEqual(c.changeBars({}), []);
});

test("alignment, reasons and warnings", () => {
  assert.equal(c.alignmentText(result.registration), "Hizalama uyumu 0,62 · dönme 3,2° · kayma 5,0 mm");
  assert.match(c.alignmentText({ quality: 0.41, rotation_deg: 1, shift_mm: 1 }), /zayıf/);
  assert.equal(c.alignmentText(null), "");
  assert.equal(c.refusalText({ error: null, result: { reason: { message: "Uymuyor." } } }), "Uymuyor.");
  assert.ok(c.refusalText({}).length > 0);
  assert.deepEqual(c.otherWarnings({ warnings: [{ code: "below_uncertainty" }, { code: "x" }] }), [{ code: "x" }]);
});

test("the pictures of the map are the sequence the server aligned", () => {
  assert.equal(c.mapSequence({ result: { reference_role: "flair" } }, {}, {}), "flair");
  assert.equal(c.mapSequence({}, { preparation: { missing: ["t1ce"] } }, { preparation: { missing: ["t1"] } }), "flair");
  assert.equal(c.mapSequence({}, {}, {}), "t1ce");
});

test("a difference just above the uncertainty does not sound certain", () => {
  const at = (grown, limit) => c.changeSentence({ regions: { WT: region(30, 22, 2, grown) }, boundary_uncertainty_cm3: { WT: limit } }, "WT");
  const near = at(9.91, 9.89);                           // the bundled sample
  assert.deepEqual([near.below, near.near], [false, true]);
  assert.match(near.text, /biraz üstünde, kesin sayma/);
  const clear = at(65.6, 32.6);
  assert.equal(clear.near, false);
  assert.doesNotMatch(clear.text, /kesin sayma/);
});
