// Pure functions of the viewer: no DOM, no WebGL, no fetch, so tests/js/ can check them with plain node.
//
// Volumes are flat arrays in "RAS order": x runs to the patient's left-to-right axis fastest, then
// y (back to front), then z (bottom to top). `dims` is always [nx, ny, nz].

export const clamp = (value, low, high) => Math.min(high, Math.max(low, value));

// The two in-plane axes of each view, and the axis one scrolls along.
export const PLANES = {
  axial: { a: 0, b: 1, axis: 2 },
  coronal: { a: 0, b: 2, axis: 1 },
  sagittal: { a: 1, b: 2, axis: 0 },
};

const strides = (dims) => [1, dims[0], dims[0] * dims[1]];

// Position 0..1 along an axis -> slice number (0-based), and back to the middle of that slice.
export const fracToIndex = (frac, count) => clamp(Math.floor(frac * count), 0, count - 1);
export const indexToFrac = (index, count) => (index + 0.5) / count;

// ---- slices of a volume --------------------------------------------------
export function slicePlane(volume, dims, plane, index) {
  const { a, b, axis } = PLANES[plane];
  const step = strides(dims);
  const width = dims[a], height = dims[b];
  const data = new volume.constructor(width * height);
  let out = 0;
  for (let j = 0; j < height; j++) {
    let at = index * step[axis] + j * step[b];
    for (let i = 0; i < width; i++, at += step[a]) data[out++] = volume[at];
  }
  return { data, width, height };
}

// Outline of one label in a slice, as line segments [x0, y0, x1, y1, ...]. Voxel i covers i..i+1.
// Marching squares over the voxel centres: corners are cut diagonally, so the line reads as a smooth
// edge. It runs `inset` voxels inside the true edge, so that the lines of two regions that touch lie
// side by side instead of on top of each other.
export function contour({ data, width, height }, label, inset = 0) {
  const segments = [];
  // Only the part of the slice that contains the label: most of a head slice is empty.
  let left0 = width, right0 = -1, bottom0 = height, top0 = -1;
  for (let j = 0, at = 0; j < height; j++)
    for (let i = 0; i < width; i++, at++)
      if (data[at] === label) {
        if (i < left0) left0 = i; if (i > right0) right0 = i;
        if (j < bottom0) bottom0 = j; if (j > top0) top0 = j;
      }
  const inside = (i, j) => i >= 0 && j >= 0 && i < width && j < height && data[j * width + i] === label;
  for (let j = bottom0 - 1; j <= top0; j++) {
    for (let i = left0 - 1; i <= right0; i++) {
      const code = (inside(i, j) ? 1 : 0) | (inside(i + 1, j) ? 2 : 0) | (inside(i + 1, j + 1) ? 4 : 0) | (inside(i, j + 1) ? 8 : 0);
      if (code === 0 || code === 15) continue;
      const move = (from, to) => (((code >> from) & 1) === ((code >> to) & 1) ? 0 : (code >> to) & 1 ? inset : -inset);
      const bottom = [i + 1 + move(0, 1), j + 0.5], top = [i + 1 + move(3, 2), j + 1.5];
      const left = [i + 0.5, j + 1 + move(0, 3)], right = [i + 1.5, j + 1 + move(1, 2)];
      const add = (p, q) => segments.push(p[0], p[1], q[0], q[1]);
      if (code === 1 || code === 14) add(left, bottom);
      else if (code === 2 || code === 13) add(bottom, right);
      else if (code === 4 || code === 11) add(right, top);
      else if (code === 8 || code === 7) add(top, left);
      else if (code === 3 || code === 12) add(left, right);
      else if (code === 6 || code === 9) add(bottom, top);
      else if (code === 5) { add(left, bottom); add(right, top); }      // two voxels touching at a corner
      else { add(bottom, right); add(top, left); }
    }
  }
  return segments;
}

// The outline as connected lines [[x, y, x, y, ...], ...] instead of loose pieces: only then can it be dashed.
export function chainLines(segments) {
  const at = new Map(), used = new Uint8Array(segments.length / 4);
  const key = (x, y) => `${x},${y}`;
  for (let i = 0; i < segments.length; i += 2) {
    const k = key(segments[i], segments[i + 1]);
    if (!at.has(k)) at.set(k, []);
    at.get(k).push(i);
  }
  const follow = (line) => {
    for (;;) {
      const next = at.get(key(line.at(-2), line.at(-1))).find((i) => !used[i >> 2]);
      if (next === undefined) return line;
      used[next >> 2] = 1;
      const other = next % 4 ? next - 2 : next + 2;
      line.push(segments[other], segments[other + 1]);
    }
  };
  const lines = [];
  for (let s = 0; s < used.length; s++) {
    if (used[s]) continue;
    used[s] = 1;
    lines.push(follow([segments[4 * s], segments[4 * s + 1], segments[4 * s + 2], segments[4 * s + 3]]));
  }
  return lines;
}

// A region of a slice as horizontal bars [x, y, length, ...], to be filled with a pattern.
export function rowRuns({ data, width, height }, label) {
  const runs = [];
  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      if (data[y * width + x] !== label) continue;
      const start = x;
      while (x < width && data[y * width + x] === label) x++;
      runs.push(start, y, x - start);
    }
  }
  return runs;
}

// ---- the slice rail ----------------------------------------------------------
// Area per axial slice, in the form of analysis.slice_profile. Used while correcting, when the
// numbers from the server no longer fit the drawing. `spacing` is mm per voxel.
export function sliceProfile(labels, dims, spacing) {
  const profile = { edema_cm2: [], necrosis_cm2: [], enhancing_cm2: [], inferior_first: true };
  for (let z = 0; z < dims[2]; z++) updateProfileSlice(profile, labels, dims, spacing, z);
  return profile;
}

export function updateProfileSlice(profile, labels, dims, spacing, z) {
  const size = dims[0] * dims[1];
  const count = [0, 0, 0, 0, 0];
  for (let i = z * size, end = i + size; i < end; i++) count[labels[i]]++;
  const cm2 = (spacing[0] * spacing[1]) / 100;
  profile.edema_cm2[z] = count[2] * cm2;
  profile.necrosis_cm2[z] = count[1] * cm2;
  profile.enhancing_cm2[z] = count[4] * cm2;
}

// What the rail needs from a profile, or null when it cannot be used (older cases have none).
export function railModel(profile, slices) {
  const parts = [profile?.enhancing_cm2, profile?.necrosis_cm2, profile?.edema_cm2];
  if (!slices || parts.some((p) => !Array.isArray(p) || p.length !== slices)) return null;
  const ordered = profile.inferior_first === false ? parts.map((p) => [...p].reverse()) : parts;
  return { enhancing: ordered[0], necrosis: ordered[1], edema: ordered[2], ...stackSlices(ordered) };
}

// Several areas per slice stacked up: how much in all, where it begins and ends, where it is largest.
export function stackSlices(parts) {
  const slices = parts[0].length;
  const total = Array.from({ length: slices }, (_, z) => parts.reduce((sum, p) => sum + p[z], 0));
  const first = total.findIndex((v) => v > 0);
  if (first < 0) return { total, first: null, last: null, peak: null, max: 0 };
  const max = Math.max(...total);
  return { total, first, last: slices - 1 - [...total].reverse().findIndex((v) => v > 0), peak: total.indexOf(max), max };
}

// The slice a key press on the rail leads to, or null when the key means nothing here.
// Home / End: first (lowest) / last (highest) slice with tumour, else of the whole scan.
export function railKey(key, slice, slices, model) {
  const target = {
    ArrowUp: slice + 1, ArrowRight: slice + 1, ArrowDown: slice - 1, ArrowLeft: slice - 1,
    PageUp: slice + 10, PageDown: slice - 10,
    Home: model?.first ?? 0, End: model?.last ?? slices - 1,
  }[key];
  return target === undefined ? null : clamp(target, 0, slices - 1);
}

// ---- contrast window -----------------------------------------------------------
// Window that shows the given values without the darkest 1 % and brightest 0.5 %.
// Zeros are the removed background, not tissue.
export function autoWindow(values) {
  const tissue = Array.from(values).filter((v) => v !== 0 && Number.isFinite(v)).sort((x, y) => x - y);
  if (tissue.length < 50) return null;
  const at = (share) => tissue[Math.round(share * (tissue.length - 1))];
  const low = at(0.01), high = at(0.995);
  return high > low ? [low, high] : null;
}

// The window a scan opens with: everything but the brightest 0.2 % of the tissue, so that a bright tumour
// keeps its inner structure. Counted on every 5th voxel, which is plenty.
export function openingWindow(volume) {
  const tissue = [];
  for (let i = 0; i < volume.length; i += 5) if (volume[i] > 0) tissue.push(volume[i]);
  if (tissue.length < 50) return null;
  tissue.sort((x, y) => x - y);
  const high = tissue[Math.floor(0.998 * (tissue.length - 1))], low = tissue[Math.floor(0.005 * tissue.length)];
  return high > low ? [low > high / 2 ? low : 0, high] : null;
}

// Narrower (factor < 1) or wider window around the same centre, never thinner than 1 % of the scan's range.
export function scaleWindow([low, high], factor, [min, max]) {
  return fitWindow((low + high) / 2, (high - low) * factor, [min, max]);
}

// Right-button drag: to the right widens, upwards brightens (both ends go down).
export function dragWindow([low, high], dx, dy, [min, max]) {
  const perPixel = (max - min) / 600;
  return fitWindow((low + high) / 2 + dy * perPixel, high - low + dx * perPixel, [min, max]);
}

function fitWindow(centre, width, [min, max]) {
  const range = max - min || 1;
  const half = clamp(width, range / 100, range * 2) / 2;
  const middle = clamp(centre, min, max);
  return [middle - half, middle + half];
}

// ---- measuring ---------------------------------------------------------------
export const distance = (p, q) => Math.hypot(p[0] - q[0], p[1] - q[1], p[2] - q[2]);

// Distance of a point to a line segment on screen: which ruler did the user click?
export function distanceToSegment([x, y], [ax, ay], [bx, by]) {
  const dx = bx - ax, dy = by - ay;
  const t = dx || dy ? clamp(((x - ax) * dx + (y - ay) * dy) / (dx * dx + dy * dy), 0, 1) : 0;
  return Math.hypot(x - (ax + t * dx), y - (ay + t * dy));
}

// ---- correcting ------------------------------------------------------------------
// A drawing session on a copy of the mask. Each stroke remembers the voxels it changed and what they
// were, so undo is exact and costs only the size of the stroke.
export class Drawing {
  constructor(labels, dims, spacing) {
    this.original = labels;
    this.labels = labels.slice();
    this.dims = dims;
    this.spacing = spacing;
    this.strokes = [];
    this.open = null;        // the stroke being drawn: voxel index -> old value
    this.changed = 0;        // voxels that differ from the original now
  }

  get canUndo() { return this.strokes.length > 0; }
  get isDirty() { return this.changed > 0; }
  get changedCm3() { return (this.changed * this.spacing[0] * this.spacing[1] * this.spacing[2]) / 1000; }

  begin() { this.open = new Map(); }

  // One round brush mark at in-plane voxel position (u, v). `diameter` is in mm. 0 erases.
  stamp(plane, index, u, v, diameter, label) {
    const { a, b, axis } = PLANES[plane];
    const step = strides(this.dims);
    const radius = diameter / 2;
    const ru = radius / this.spacing[a], rv = radius / this.spacing[b];
    // The voxel under the pointer is always painted, also with a brush smaller than a voxel.
    this.#set(index * step[axis] + clamp(Math.floor(v), 0, this.dims[b] - 1) * step[b] + clamp(Math.floor(u), 0, this.dims[a] - 1) * step[a], label);
    for (let j = Math.max(0, Math.floor(v - rv)); j <= Math.min(this.dims[b] - 1, Math.floor(v + rv)); j++) {
      for (let i = Math.max(0, Math.floor(u - ru)); i <= Math.min(this.dims[a] - 1, Math.floor(u + ru)); i++) {
        const du = (i + 0.5 - u) * this.spacing[a], dv = (j + 0.5 - v) * this.spacing[b];
        if (du * du + dv * dv <= radius * radius) this.#set(index * step[axis] + j * step[b] + i * step[a], label);
      }
    }
  }

  // Marks from one pointer position to the next, close enough together to leave no gaps.
  line(plane, index, from, to, diameter, label) {
    const { a, b } = PLANES[plane];
    const length = Math.hypot((to[0] - from[0]) * this.spacing[a], (to[1] - from[1]) * this.spacing[b]);
    const steps = Math.max(1, Math.ceil(length / Math.max(0.5, diameter / 4)));
    for (let s = 1; s <= steps; s++) {
      const t = s / steps;
      this.stamp(plane, index, from[0] + (to[0] - from[0]) * t, from[1] + (to[1] - from[1]) * t, diameter, label);
    }
  }

  // Ends the stroke. Returns false when it changed nothing (then there is nothing to undo either).
  commit() {
    const stroke = this.open;
    this.open = null;
    if (!stroke?.size) return false;
    this.strokes.push(stroke);
    return true;
  }

  undo() {
    if (this.open) this.commit();
    const stroke = this.strokes.pop();
    if (!stroke) return false;
    for (const [at, before] of stroke) this.#write(at, before);
    return true;
  }

  #set(at, label) {
    const before = this.labels[at];
    if (before === label) return;
    if (!this.open.has(at)) this.open.set(at, before);
    this.#write(at, label);
  }

  #write(at, label) {
    const wasChanged = this.labels[at] !== this.original[at];
    this.labels[at] = label;
    this.changed += (label !== this.original[at] ? 1 : 0) - (wasChanged ? 1 : 0);
  }
}

// ---- side by side ---------------------------------------------------------------
// The two scans are not registered, so "the same slice" does not exist. Both sides move by the same
// number of millimetres away from where they were linked (their own largest slices).
export const linkedPosition = (anchor, leaderAnchor, leaderNow) => anchor.map((v, i) => v + leaderNow[i] - leaderAnchor[i]);

// ---- 3D surfaces ----------------------------------------------------------------
// Copy a box of `volume` into a float field with a one voxel empty border: accept(value) -> number.
export function cropField(volume, dims, [lo, hi], accept) {
  const size = [hi[0] - lo[0] + 3, hi[1] - lo[1] + 3, hi[2] - lo[2] + 3];
  const field = new Float32Array(size[0] * size[1] * size[2]);
  for (let z = lo[2]; z <= hi[2]; z++) {
    for (let y = lo[1]; y <= hi[1]; y++) {
      let from = lo[0] + dims[0] * (y + dims[1] * z);
      let to = 1 + size[0] * (y - lo[1] + 1 + size[1] * (z - lo[2] + 1));
      for (let x = lo[0]; x <= hi[0]; x++) field[to++] = accept(volume[from++]);
    }
  }
  return { field, dims: size, origin: [lo[0] - 1, lo[1] - 1, lo[2] - 1] };
}

// Smallest box around the voxels that `accept` keeps, or null.
export function boundingBox(volume, dims, accept) {
  const lo = [...dims], hi = [-1, -1, -1];
  let at = 0;
  for (let z = 0; z < dims[2]; z++)
    for (let y = 0; y < dims[1]; y++)
      for (let x = 0; x < dims[0]; x++, at++)
        if (accept(volume[at])) {
          if (x < lo[0]) lo[0] = x; if (x > hi[0]) hi[0] = x;
          if (y < lo[1]) lo[1] = y; if (y > hi[1]) hi[1] = y;
          if (z < lo[2]) lo[2] = z; if (z > hi[2]) hi[2] = z;
        }
  return hi[0] < 0 ? null : [lo, hi];
}

// Small blur (1-2-1 in each direction): turns voxel stairs into a slope the surface can follow.
export function blur(field, dims, times = 1) {
  const step = strides(dims);
  for (let n = 0; n < times; n++) {
    for (let axis = 0; axis < 3; axis++) {
      const s = step[axis], out = new Float32Array(field.length);
      let at = 0;
      for (let z = 0; z < dims[2]; z++)
        for (let y = 0; y < dims[1]; y++)
          for (let x = 0; x < dims[0]; x++, at++) {
            const here = axis === 0 ? x : axis === 1 ? y : z;
            const before = here > 0 ? field[at - s] : 0, after = here < dims[axis] - 1 ? field[at + s] : 0;
            out[at] = (before + 2 * field[at] + after) / 4;
          }
      field = out;
    }
  }
  return field;
}

// Every second voxel in each direction (mean of 2×2×2): enough detail for the brain's outer surface.
export function halve(volume, dims) {
  const half = dims.map((n) => Math.floor(n / 2));
  const out = new Float32Array(half[0] * half[1] * half[2]);
  const row = dims[0], page = dims[0] * dims[1];
  let to = 0;
  for (let z = 0; z < half[2]; z++)
    for (let y = 0; y < half[1]; y++)
      for (let x = 0; x < half[0]; x++) {
        const i = 2 * x + row * 2 * y + page * 2 * z;
        out[to++] = (volume[i] + volume[i + 1] + volume[i + row] + volume[i + row + 1] +
          volume[i + page] + volume[i + page + 1] + volume[i + page + row] + volume[i + page + row + 1]) / 8;
      }
  return { field: out, dims: half };
}

// Triangles of the surface where the field crosses `level` ("surface nets": one point per cell that the
// surface passes through, at the mean of its edge crossings; same purpose as marching cubes, but with
// evenly shaped triangles and no lookup tables). Positions are in voxel centres of the field.
export function surfaceNets(field, dims, level) {
  const [nx, ny, nz] = dims;
  const step = strides(dims);
  const positions = [], indices = [];
  const pointOf = new Int32Array(field.length).fill(-1);
  for (let z = 0; z < nz - 1; z++) {
    for (let y = 0; y < ny - 1; y++) {
      for (let x = 0; x < nx - 1; x++) {
        const at = x + step[1] * y + step[2] * z;
        let mask = 0;
        for (let c = 0; c < 8; c++)
          if (field[at + (c & 1) + (c & 2 ? step[1] : 0) + (c & 4 ? step[2] : 0)] > level) mask |= 1 << c;
        if (mask === 0 || mask === 255) continue;
        let px = 0, py = 0, pz = 0, crossings = 0;
        for (let c = 0; c < 8; c++) {
          for (let d = 1; d <= 4; d <<= 1) {
            if (c & d || ((mask >> c) & 1) === ((mask >> (c | d)) & 1)) continue;
            const from = field[at + (c & 1) + (c & 2 ? step[1] : 0) + (c & 4 ? step[2] : 0)];
            const e = c | d;
            const to = field[at + (e & 1) + (e & 2 ? step[1] : 0) + (e & 4 ? step[2] : 0)];
            const t = (level - from) / (to - from);
            px += (c & 1) + (d === 1 ? t : 0);
            py += ((c >> 1) & 1) + (d === 2 ? t : 0);
            pz += ((c >> 2) & 1) + (d === 4 ? t : 0);
            crossings++;
          }
        }
        pointOf[at] = positions.length / 3;
        positions.push(x + px / crossings, y + py / crossings, z + pz / crossings);
        // One quad for each crossed edge that starts at this cell's corner; its four cells are done.
        const solid = mask & 1;
        for (let axis = 0; axis < 3; axis++) {
          const u = (axis + 1) % 3, v = (axis + 2) % 3, here = [x, y, z];
          if (here[u] === 0 || here[v] === 0 || ((mask >> (1 << axis)) & 1) === solid) continue;
          const p0 = pointOf[at], p1 = pointOf[at - step[u]], p2 = pointOf[at - step[u] - step[v]], p3 = pointOf[at - step[v]];
          if (solid) indices.push(p0, p1, p2, p0, p2, p3);       // counter-clockwise seen from outside
          else indices.push(p0, p2, p1, p0, p3, p2);
        }
      }
    }
  }
  return { positions: new Float32Array(positions), indices: new Uint32Array(indices) };
}

// Smooth shading: the mean direction of the triangles around each point.
export function vertexNormals(positions, indices) {
  const normals = new Float32Array(positions.length);
  for (let i = 0; i < indices.length; i += 3) {
    const [a, b, c] = [indices[i] * 3, indices[i + 1] * 3, indices[i + 2] * 3];
    const ux = positions[b] - positions[a], uy = positions[b + 1] - positions[a + 1], uz = positions[b + 2] - positions[a + 2];
    const vx = positions[c] - positions[a], vy = positions[c + 1] - positions[a + 1], vz = positions[c + 2] - positions[a + 2];
    const n = [uy * vz - uz * vy, uz * vx - ux * vz, ux * vy - uy * vx];
    for (const p of [a, b, c]) { normals[p] += n[0]; normals[p + 1] += n[1]; normals[p + 2] += n[2]; }
  }
  for (let i = 0; i < normals.length; i += 3) {
    const length = Math.hypot(normals[i], normals[i + 1], normals[i + 2]) || 1;
    normals[i] /= length; normals[i + 1] /= length; normals[i + 2] /= length;
  }
  return normals;
}
