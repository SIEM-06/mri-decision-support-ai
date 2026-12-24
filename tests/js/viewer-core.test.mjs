// Run: node --test "tests/js/*.test.mjs"
import assert from "node:assert/strict";
import { test } from "node:test";

import {
  Drawing, autoWindow, blur, boundingBox, chainLines, contour, cropField, distance, distanceToSegment, dragWindow, fracToIndex,
  halve, indexToFrac, linkedPosition, openingWindow, railKey, railModel, rowRuns, scaleWindow, slicePlane, sliceProfile, stackSlices,
  surfaceNets, vertexNormals,
} from "../../frontend/viewer-core.js";

const grid = (dims, value) => {
  const out = new Uint8Array(dims[0] * dims[1] * dims[2]);
  let at = 0;
  for (let z = 0; z < dims[2]; z++) for (let y = 0; y < dims[1]; y++) for (let x = 0; x < dims[0]; x++) out[at++] = value(x, y, z);
  return out;
};

test("slice positions survive the round trip and stay inside the scan", () => {
  for (let i = 0; i < 155; i++) assert.equal(fracToIndex(indexToFrac(i, 155), 155), i);
  assert.equal(fracToIndex(1, 155), 154);
  assert.equal(fracToIndex(-0.1, 155), 0);
});

test("slicePlane reads the right voxels in every view", () => {
  const dims = [3, 4, 5];
  const volume = grid(dims, (x, y, z) => x + 10 * y + 40 * z);
  assert.equal(slicePlane(volume, dims, "axial", 2).data[1 + 3 * 3], 1 + 30 + 80);
  assert.deepEqual([slicePlane(volume, dims, "coronal", 1).width, slicePlane(volume, dims, "coronal", 1).height], [3, 5]);
  assert.equal(slicePlane(volume, dims, "coronal", 1).data[2 + 3 * 4], 2 + 10 + 160);
  assert.equal(slicePlane(volume, dims, "sagittal", 2).data[3 + 4 * 4], 2 + 30 + 160);
});

test("contour closes around a region, also at the border of the picture", () => {
  const plane = { data: Uint8Array.from([4, 4, 0, 4, 4, 0, 0, 0, 0]), width: 3, height: 3 };
  const segments = contour(plane, 4);
  const ends = new Map();
  for (let i = 0; i < segments.length; i += 2) {
    const key = `${segments[i]},${segments[i + 1]}`;
    ends.set(key, (ends.get(key) ?? 0) + 1);
  }
  assert.ok(segments.length > 0);
  assert.ok([...ends.values()].every((n) => n === 2), "every point joins exactly two segments");
  assert.ok(Math.min(...segments) >= 0 && Math.max(...segments) <= 2);
  assert.equal(contour(plane, 1).length, 0);
});

test("rail model: first, last and largest tumour slice, and null for older cases", () => {
  const profile = { edema_cm2: [0, 1, 2, 0, 0], necrosis_cm2: [0, 0, 1, 0, 0], enhancing_cm2: [0, 0, 1, 1, 0], inferior_first: true };
  const model = railModel(profile, 5);
  assert.deepEqual([model.first, model.last, model.peak, model.max], [1, 3, 2, 4]);
  assert.equal(railModel({ ...profile, inferior_first: false }, 5).first, 1);
  assert.equal(railModel(undefined, 5), null);
  assert.equal(railModel(profile, 6), null, "a profile of another grid is not used");
  const empty = [0, 0, 0, 0, 0];
  assert.equal(railModel({ edema_cm2: empty, necrosis_cm2: empty, enhancing_cm2: empty }, 5).first, null);
});

test("rail keys", () => {
  const model = { first: 40, last: 90 };
  assert.equal(railKey("ArrowUp", 50, 155, model), 51);
  assert.equal(railKey("ArrowDown", 50, 155, model), 49);
  assert.equal(railKey("PageUp", 150, 155, model), 154);
  assert.equal(railKey("PageDown", 50, 155, model), 40);
  assert.equal(railKey("Home", 50, 155, model), 40);
  assert.equal(railKey("End", 50, 155, model), 90);
  assert.equal(railKey("End", 50, 155, null), 154);
  assert.equal(railKey("x", 50, 155, model), null);
});

test("slice profile counts areas in cm² per label", () => {
  const dims = [10, 10, 2];
  const labels = grid(dims, (x, y, z) => (z === 1 ? (x < 5 ? 2 : y < 2 ? 4 : 1) : 0));
  const profile = sliceProfile(labels, dims, [1, 2, 3]);
  assert.deepEqual(profile.edema_cm2, [0, 1]);
  assert.deepEqual(profile.enhancing_cm2, [0, 0.2]);
  assert.deepEqual(profile.necrosis_cm2, [0, 0.8]);
});

test("contrast: auto ignores the background, narrow and wide keep the centre", () => {
  const values = [...Array(500).fill(0), ...Array.from({ length: 1000 }, (_, i) => 100 + i)];
  const [low, high] = autoWindow(values);
  assert.ok(low >= 100 && low < 130 && high > 1050 && high < 1100);
  assert.equal(autoWindow([0, 0, 5]), null);
  const narrow = scaleWindow([100, 500], 0.8, [0, 1000]);
  assert.ok(Math.abs(narrow[0] - 140) < 1e-9 && Math.abs(narrow[1] - 460) < 1e-9);
  let window = [100, 500];
  for (let i = 0; i < 50; i++) window = scaleWindow(window, 0.8, [0, 1000]);
  assert.ok(window[1] - window[0] >= 9.99, "never collapses");
  assert.ok(dragWindow([100, 500], 60, 0, [0, 600])[1] > 500);
  assert.ok(dragWindow([100, 500], 0, -60, [0, 600])[0] < 100, "dragging up brightens");
});

test("the opening window leaves room for a bright tumour", () => {
  // Every 7th voxel is a tumour up to five times brighter than the brain: it must not be cut to plain white.
  const [low, high] = openingWindow(Array.from({ length: 15000 }, (_, i) => (i < 5000 ? 0 : i % 7 ? 200 : 600 + (i - 5000) / 25)));
  assert.equal(low, 0);
  assert.ok(high > 980 && high <= 1000, `ends at ${high}`);
  assert.equal(openingWindow(Array(1000).fill(0)), null, "an empty scan has no window");
});

test("an inset outline stays inside its own region, so two neighbours never overlap", () => {
  const plane = { data: Uint8Array.from({ length: 64 }, (_, i) => (i % 8 < 4 ? 1 : 4)), width: 8, height: 8 };
  const xs = (label) => contour(plane, label, 0.2).filter((_, i) => i % 2 === 0);
  assert.ok(Math.max(...xs(1)) < 4 && Math.min(...xs(4)) > 4);
});

test("measuring", () => {
  assert.equal(distance([0, 0, 0], [3, 4, 12]), 13);
  assert.equal(distanceToSegment([5, 3], [0, 0], [10, 0]), 3);
  assert.equal(distanceToSegment([-3, 4], [0, 0], [10, 0]), 5);
});

test("drawing: brush size is in mm, undo restores the exact mask", () => {
  const dims = [20, 20, 3];
  const start = grid(dims, (x, y, z) => (z === 1 && x < 5 ? 2 : 0));
  const drawing = new Drawing(start, dims, [1, 2, 3]);
  drawing.begin();
  drawing.stamp("axial", 1, 10.5, 10.5, 8, 4);
  assert.ok(drawing.commit());
  const row = (y) => drawing.labels.slice(20 * y + 400, 20 * y + 420).filter((v) => v === 4).length;
  assert.equal(row(10), 9);                                   // 8 mm wide at 1 mm: centre ± 4
  assert.equal(drawing.labels[10 + 20 * 13 + 400], 0);        // 3 voxels = 6 mm away in y
  assert.equal(drawing.labels[10 + 20 * 12 + 400], 4);        // 2 voxels = 4 mm
  assert.ok(drawing.isDirty && drawing.changedCm3 > 0);
  drawing.begin();
  drawing.line("axial", 1, [2.5, 2.5], [2.5, 17.5], 1, 0);    // erase across the edema
  drawing.commit();
  assert.equal(drawing.labels[2 + 20 * 9 + 400], 0);
  assert.ok(drawing.undo() && drawing.undo());
  assert.deepEqual(drawing.labels, start);
  assert.equal(drawing.isDirty, false);
  assert.equal(drawing.undo(), false);
});

test("drawing: painting something and painting it back is not a change", () => {
  const drawing = new Drawing(new Uint8Array(27), [3, 3, 3], [1, 1, 1]);
  drawing.begin(); drawing.stamp("coronal", 1, 1.5, 1.5, 0.5, 1); drawing.commit();
  assert.equal(drawing.labels[13], 1);
  drawing.begin(); drawing.stamp("sagittal", 1, 1.5, 1.5, 0.5, 0); drawing.commit();
  assert.equal(drawing.isDirty, false);
  assert.equal(drawing.canUndo, true);
  drawing.begin(); drawing.stamp("axial", 1, 1.5, 1.5, 0.5, 0);
  assert.equal(drawing.commit(), false, "a stroke without effect leaves no undo step");
});

test("linked scrolling moves both sides by the same distance", () => {
  assert.deepEqual(linkedPosition([1, 2, 30], [0, 0, 50], [0, 0, 57]), [1, 2, 37]);
});

test("surface nets: closed, outward and at the right place", () => {
  const dims = [20, 20, 20];
  const ball = grid(dims, (x, y, z) => (Math.hypot(x - 10, y - 9, z - 11) <= 6 ? 1 : 0));
  const box = boundingBox(ball, dims, (v) => v > 0);
  assert.deepEqual(box, [[4, 3, 5], [16, 15, 17]]);
  const crop = cropField(ball, dims, box, (v) => v);
  const { positions, indices } = surfaceNets(blur(crop.field, crop.dims, 1), crop.dims, 0.5);
  const edges = new Map();
  let volume = 0;
  for (let i = 0; i < indices.length; i += 3) {
    const t = [indices[i], indices[i + 1], indices[i + 2]];
    for (let k = 0; k < 3; k++) {
      const [a, b] = [t[k], t[(k + 1) % 3]];
      edges.set(`${a}>${b}`, (edges.get(`${a}>${b}`) ?? 0) + 1);
    }
    const [p, q, r] = t.map((v) => positions.slice(v * 3, v * 3 + 3));
    volume += (p[0] * (q[1] * r[2] - q[2] * r[1]) - p[1] * (q[0] * r[2] - q[2] * r[0]) + p[2] * (q[0] * r[1] - q[1] * r[0])) / 6;
  }
  for (const key of edges.keys()) assert.ok(edges.has(key.split(">").reverse().join(">")), "every edge has its partner");
  assert.ok(Math.abs(volume - (4 / 3) * Math.PI * 216) < 60, `volume ${volume}`);
  const normals = vertexNormals(positions, indices);
  assert.ok(Math.abs(Math.hypot(normals[0], normals[1], normals[2]) - 1) < 1e-5);
  assert.equal(boundingBox(new Uint8Array(8), [2, 2, 2], (v) => v > 0), null);
  assert.deepEqual(halve(new Uint8Array(64).fill(3), [4, 4, 4]).dims, [2, 2, 2]);
});

test("an outline becomes one closed line per edge, so that it can be dashed", () => {
  // Two separate unit squares, their pieces in mixed order and direction.
  const square = (x, y) => [[x, y, x + 1, y], [x + 1, y + 1, x + 1, y], [x + 1, y + 1, x, y + 1], [x, y, x, y + 1]];
  const lines = chainLines([square(0, 0), square(5, 5)].flatMap((s) => [s[2], s[0], s[3], s[1]]).flat());
  assert.equal(lines.length, 2);
  for (const line of lines) {
    assert.equal(line.length, 10);                                           // 4 pieces, back at the start
    assert.deepEqual(line.slice(0, 2), line.slice(-2));
  }
  assert.deepEqual(chainLines([]), []);
});

test("a region as horizontal runs", () => {
  const slice = { width: 4, height: 2, data: Uint8Array.of(3, 3, 0, 3, 0, 3, 3, 3) };
  assert.deepEqual(rowRuns(slice, 3), [0, 0, 2, 3, 0, 1, 1, 1, 3]);
  assert.deepEqual(rowRuns(slice, 1), []);
});

test("areas per slice stacked up", () => {
  assert.deepEqual(stackSlices([[0, 1, 0, 0], [0, 1, 3, 0]]), { total: [0, 2, 3, 0], first: 1, last: 2, peak: 2, max: 3 });
  assert.equal(stackSlices([[0, 0]]).peak, null);
});
