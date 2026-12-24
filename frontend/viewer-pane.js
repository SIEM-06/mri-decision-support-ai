// One picture area: NiiVue draws the scan (WebGL), a 2D canvas on top draws everything about the mask.
//
// Why the mask is not a NiiVue overlay: outlines, layer switches, the brush and the instability layer
// change often. On a 2D canvas they cost nothing on the graphics card, the lines stay sharp at any zoom
// and have exactly the legend's colours. The graphics card only gets work when the scan itself or its
// contrast changes (`show` and `setWindow`).
//
// Positions are kept as fractions 0..1 of the scan in RAS order, which all sequences of a case share.

import { Niivue, SHOW_RENDER, SLICE_TYPE } from "./vendor/niivue.js";

import { LAYERS, number } from "./common.js";
import { PLANES, boundingBox, chainLines, clamp, contour, distance, distanceToSegment, dragWindow, fracToIndex, indexToFrac, openingWindow, rowRuns, slicePlane } from "./viewer-core.js";
import { SliceRail } from "./viewer-rail.js";

const TYPE = { axial: SLICE_TYPE.AXIAL, coronal: SLICE_TYPE.CORONAL, sagittal: SLICE_TYPE.SAGITTAL };
const PLANE_OF = { [SLICE_TYPE.AXIAL]: "axial", [SLICE_TYPE.CORONAL]: "coronal", [SLICE_TYPE.SAGITTAL]: "sagittal" };
// Letters at the left, right and top edge. Radiological convention: the patient's right is on the left.
const EDGE_LETTERS = { axial: ["R", "L", "A"], coronal: ["R", "L", "S"], sagittal: ["P", "A", "S"] };
const INSTABILITY = { 1: [198, 134, 255, 110], 2: [214, 160, 255, 215] };
const PAPER = "#ecefef";
const INSET = 0.2;               // outlines run this far (voxels) inside their region
const FONT = "500 12px 'IBM Plex Mono', ui-monospace, Consolas, monospace";

export class Pane {
  // `element` holds .rail and .pane-view > canvas.scan + canvas.marks. `look()` returns how to draw the
  // mask right now; `on` holds the callbacks (move, window, tool...).
  constructor(element, look, on = {}) {
    this.element = element;
    this.view = element.querySelector(".pane-view");
    this.scan = element.querySelector("canvas.scan");
    this.marks = element.querySelector("canvas.marks");
    this.look = look;
    this.on = on;
    this.image = null;
    this.mask = null;
    this.stability = null;
    this.head = null;           // the box around the head in mm: [[min, max] for x, y, z]
    this.maskVersion = 0;       // raised by every change of the mask, so cached outlines are redone
    this.slices = {};           // plane -> prepared outlines and fill of the slice on screen
    this.layout = "multi";
    this.plane = "axial";       // the plane used last: arrow keys and "Oto" contrast act on it
    this.rulers = [];           // { plane, index, p, q, mm }: p and q are positions (fractions)
    this.modelLines = [];       // the same, plus `text`
    this.tool = null;           // null | "measure" | "draw"
    this.lost = false;          // the graphics card dropped this picture; only a reload brings it back
    this.pointer = null;        // where the mouse is, for the rubber band and the brush ring
    this.ghost = null;          // where the mouse is on the other, aligned scan: { plane, frac }
    this.rail = new SliceRail(element.querySelector(".rail"), (slice) => this.goToSlice("axial", slice));
    this.nv = new Niivue({
      interactive: false,                 // pointer and keys are handled here, not by NiiVue
      backColor: [0, 0, 0, 1],
      crosshairWidth: 0,                  // drawn with the marks, always one pixel wide
      isRadiologicalConvention: true,     // patient's right on the left of the picture
      isOrientationTextVisible: false,
      multiplanarShowRender: SHOW_RENDER.NEVER,
      dragAndDropEnabled: false,
      logLevel: "error",
      loadingText: "",
    });
  }

  async init() {
    this.scan.addEventListener("webglcontextlost", () => {
      this.lost = true;
      this.scan.style.visibility = "hidden";      // the browser paints a lost canvas white
      this.drawMarks();         // clears them: outlines without the scan would be misleading
      this.on.lost?.();
    });
    await this.nv.attachToCanvas(this.scan);
    this.#cropToHead();
    // NiiVue also redraws by itself (window size): the marks must follow every time.
    const drawScan = this.nv.drawScene.bind(this.nv);
    this.nv.drawScene = () => { if (this.lost) return undefined; this.#arrange(); const result = drawScan(); this.drawMarks(); return result; };
    this.#listen();
    this.nv.resizeListener();
  }

  // ---- what is shown ----------------------------------------------------------
  get dims() { return this.image ? this.image.dimsRAS.slice(1, 4) : null; }
  get frac() { return Array.from(this.nv.scene.crosshairPos); }

  // Exchange the scan. One upload to the graphics card and one drawing; the position stays.
  show(image, frac = null) {
    this.image = image;
    if (!image.opening) {                                     // the window "Sıfırla" goes back to
      const { scl_slope: slope, scl_inter: offset } = image.hdr;
      image.opening = openingWindow(image.img)?.map((v) => v * (slope || 1) + (offset || 0)) ?? [image.cal_min, image.cal_max];
      [image.cal_min, image.cal_max] = image.opening;
    }
    this.#findHead();
    if (frac) this.nv.scene.crosshairPos = frac;
    this.nv.volumes = [image];
    this.nv.back = image;
    this.nv.overlays = [];
    if (!this.lost) this.nv.updateGLVolume();
    this.#moved();
  }

  // Skull-stripped scans have wide empty margins. Every view shows only the box around the head, as large as
  // its place allows. Found once per case, so the picture does not jump between sequences.
  #findHead() {
    if (this.head) return;
    const { dims, image } = this;
    const [lo, hi] = boundingBox(image.img2RAS(), dims, (v) => v > 0) ?? [[0, 0, 0], dims.map((n) => n - 1)];
    const from = image.convertFrac2MM([0, 0, 0]), to = image.convertFrac2MM([1, 1, 1]);
    const at = (k, voxel) => from[k] + (voxel / dims[k]) * (to[k] - from[k]);
    this.head = [0, 1, 2].map((k) => [at(k, lo[k]), at(k, hi[k] + 1)]);
  }

  // NiiVue asks these two functions how big a view is and which part of the scan (in mm) it covers.
  #cropToHead() {
    const { nv } = this, whole = nv.screenFieldOfViewExtendedVox.bind(nv);
    let place = [1, 1];
    nv.calculateWidthHeight = (type, scale, width, height) => (place = [width, height]);
    nv.screenFieldOfViewExtendedVox = (type) => {
      const area = whole(type);
      if (!this.head || !(type in PLANE_OF)) return area;
      const { a, b } = PLANES[PLANE_OF[type]], margin = 1.1;
      const size = [a, b].map((k) => (this.head[k][1] - this.head[k][0]) * margin);
      const mmPerPixel = Math.max(size[0] / place[0], size[1] / place[1]);        // the same in both directions
      [a, b].forEach((k, i) => {
        const middle = (this.head[k][0] + this.head[k][1]) / 2, half = (mmPerPixel * place[i]) / 2;
        area.mnMM[i] = middle - half;
        area.mxMM[i] = middle + half;
        area.fovMM[i] = 2 * half;
      });
      return area;
    };
  }

  setMask(mask) { this.mask = mask; this.maskChanged(); }
  maskChanged() { this.maskVersion++; this.drawMarks(); }

  clear() {
    this.image = this.mask = this.stability = this.ghost = null;
    this.rulers = []; this.modelLines = [];
    this.slices = {};
    this.head = null;
    this.nv.scene.crosshairPos = [0.5, 0.5, 0.5];
    this.nv.volumes = []; this.nv.overlays = []; this.nv.back = null;
    this.nv.drawScene();
  }

  // For good: gives the graphics memory back.
  destroy() {
    this.clear();
    this.lost = true;           // on purpose, so nobody is told
    this.on = {};
    this.nv.cleanup();
    this.nv.gl.getExtension("WEBGL_lose_context")?.loseContext();
  }

  setLayout(layout) {
    this.layout = layout;
    if (layout !== "multi") this.plane = layout;
    this.element.dataset.layout = layout;
    if (this.image) this.nv.drawScene();
  }

  // Big axial view and two small ones: beside it on a wide area, below it on a tall one.
  #arrange() {
    const tall = this.view.clientWidth < this.view.clientHeight * 0.95;
    this.element.dataset.tall = String(tall);
    const tiles = {
      multi: tall
        ? [["axial", [0, 0, 1, 0.64]], ["coronal", [0, 0.64, 0.5, 0.36]], ["sagittal", [0.5, 0.64, 0.5, 0.36]]]
        : [["axial", [0, 0, 0.62, 1]], ["coronal", [0.62, 0, 0.38, 0.5]], ["sagittal", [0.62, 0.5, 0.38, 0.5]]],
    }[this.layout] ?? [[this.layout, [0, 0, 1, 1]]];
    this.nv.customLayout = tiles.map(([plane, position]) => ({ sliceType: TYPE[plane], position }));
    this.nv.opts.sliceType = SLICE_TYPE.MULTIPLANAR;
  }

  // ---- position --------------------------------------------------------------
  moveTo(frac, { silent = false } = {}) {
    if (!this.image || this.lost) return;
    this.nv.scene.crosshairPos = frac.map((v) => clamp(v, 0, 1));
    this.requestDraw();
    this.#moved(silent);
  }

  // Scanner millimetres (what the measurements use) -> position. Exact for tilted scans too.
  fracOf(mm) { return Array.from(this.image.convertMM2Frac(mm, true)); }
  mmOf(frac) { return Array.from(this.image.convertFrac2MM(frac, true)).slice(0, 3); }

  index(plane) { const { axis } = PLANES[plane]; return fracToIndex(this.frac[axis], this.dims[axis]); }

  goToSlice(plane, index) {
    if (!this.image) return;
    const { axis } = PLANES[plane], frac = this.frac;
    this.plane = plane;
    frac[axis] = indexToFrac(clamp(index, 0, this.dims[axis] - 1), this.dims[axis]);
    this.moveTo(frac);
  }

  #moved(silent = false) {
    this.rail.setSlice(this.index("axial"));
    this.on.move?.(this, silent);
  }

  requestDraw() {
    this.frame ??= requestAnimationFrame(() => { this.frame = null; this.nv.drawScene(); });
  }

  // ---- contrast --------------------------------------------------------------
  get range() { return [this.image.global_min, this.image.global_max]; }
  get window() { return [this.image.cal_min, this.image.cal_max]; }

  setWindow([low, high]) {
    this.image.cal_min = low;
    this.image.cal_max = high;
    this.windowFrame ??= requestAnimationFrame(() => {
      this.windowFrame = null;
      if (!this.image || this.lost) return;
      this.nv.refreshLayers(this.image, 0);
      this.nv.drawScene();
    });
    this.on.window?.(this);
  }

  // Intensities of the slice on screen, in the scan's own units.
  sliceValues() {
    const { hdr } = this.image;
    const slope = hdr.scl_slope || 1, offset = hdr.scl_inter || 0;
    const { data } = slicePlane(this.image.img2RAS(), this.dims, this.plane, this.index(this.plane));
    return Array.from(data, (v) => v * slope + offset);
  }

  // ---- from screen to scan and back ----------------------------------------------
  // The views on the canvas, in device pixels. `box`: left, top, width, height of the view.
  // Position u (0..1) of the scan lies at x0 + u * (x1 - x0), which can be outside the box when enlarged.
  #tiles() {
    if (!this.image) return [];
    const from = this.image.convertFrac2MM([0, 0, 0]), to = this.image.convertFrac2MM([1, 1, 1]);
    return this.nv.screenSlices.filter((s) => s.axCorSag in PLANE_OF).map((s) => {
      const plane = PLANE_OF[s.axCorSag], { a, b } = PLANES[plane];
      let [left, top, width, height] = s.leftTopWidthHeight;
      const mirrored = width < 0;
      if (mirrored) { left += width; width = -width; }
      const x = (mm) => { const share = (mm - s.leftTopMM[0]) / s.fovMM[0]; return left + (mirrored ? 1 - share : share) * width; };
      const y = (mm) => top + (1 - (mm - s.leftTopMM[1]) / s.fovMM[1]) * height;
      return { plane, box: [left, top, width, height], x0: x(from[a]), x1: x(to[a]), y0: y(from[b]), y1: y(to[b]) };
    });
  }

  // The view and position under a pointer event, or null beside the pictures. `plane` keeps a drag
  // inside the view where it started.
  #locate(event, plane = null) {
    const box = this.scan.getBoundingClientRect(), ratio = this.scan.width / box.width;
    const px = (event.clientX - box.left) * ratio, py = (event.clientY - box.top) * ratio;
    for (const tile of this.#tiles()) {
      if (plane && tile.plane !== plane) continue;
      const u = (px - tile.x0) / (tile.x1 - tile.x0), v = (py - tile.y0) / (tile.y1 - tile.y0);
      const [left, top, width, height] = tile.box;
      if (!plane && (px < left || px > left + width || py < top || py > top + height)) continue;
      const { a, b, axis } = PLANES[tile.plane], frac = this.frac;
      frac[a] = clamp(u, 0, 0.99999); frac[b] = clamp(v, 0, 0.99999);
      frac[axis] = indexToFrac(this.index(tile.plane), this.dims[axis]);
      return { plane: tile.plane, index: this.index(tile.plane), frac, px: [px, py], tile };
    }
    return null;
  }

  voxelAt({ plane, frac }) { const { a, b } = PLANES[plane]; return [frac[a] * this.dims[a], frac[b] * this.dims[b]]; }

  // ---- pointer ---------------------------------------------------------------
  #listen() {
    const scan = this.scan;
    let drag = null;            // { kind, plane, ... } while a button is down
    scan.addEventListener("contextmenu", (event) => event.preventDefault());
    scan.addEventListener("pointerdown", (event) => {
      if (!this.image || this.lost || drag) return;
      scan.focus({ preventScroll: true });
      if (event.button === 2) {
        drag = { kind: "window", x: event.clientX, y: event.clientY, start: this.window };
      } else if (event.button === 0) {
        const hit = this.#locate(event);
        if (!hit) return;
        this.plane = hit.plane;
        this.pointer = hit;
        drag = { kind: this.tool ?? "move", plane: hit.plane, first: hit };
        if (drag.kind === "move") this.moveTo(hit.frac);
        else this.on.toolStart?.(this, hit);
      } else return;
      scan.setPointerCapture(event.pointerId);
      event.preventDefault();
    });
    scan.addEventListener("pointermove", (event) => {
      if (!this.image) return;
      if (drag?.kind === "window")
        return this.setWindow(dragWindow(drag.start, event.clientX - drag.x, event.clientY - drag.y, this.range));
      const hit = this.#locate(event, drag?.plane);
      this.pointer = hit;
      this.on.hover?.(this, hit);
      if (drag?.kind === "move") { if (hit) this.moveTo(hit.frac); }
      else if (this.tool) { if (hit) this.on.toolMove?.(this, hit, Boolean(drag)); this.requestMarks(); }
    });
    const end = (event) => {
      if (!drag) return;
      const done = drag;
      drag = null;
      if (this.tool && done.kind === this.tool) this.on.toolEnd?.(this, this.#locate(event, done.plane), done.first);
    };
    scan.addEventListener("pointerup", end);
    scan.addEventListener("pointercancel", end);
    scan.addEventListener("pointerleave", () => { this.on.hover?.(this, null); if (!drag) { this.pointer = null; this.requestMarks(); } });

    let rest = 0;               // a touchpad sends many small steps: collect them until they make a slice
    scan.addEventListener("wheel", (event) => {
      const hit = this.image && this.#locate(event);
      if (!hit) return;
      event.preventDefault();
      rest += event.deltaMode === 0 ? event.deltaY / 40 : event.deltaY;
      const steps = Math.abs(event.deltaY) >= 50 || event.deltaMode ? Math.sign(event.deltaY) : Math.trunc(rest);
      if (!steps) return;
      rest = 0;
      this.goToSlice(hit.plane, this.index(hit.plane) - steps);     // down = towards the feet, like the rail
    }, { passive: false });
  }

  // ---- drawing the marks -----------------------------------------------------------
  requestMarks() {
    this.marksFrame ??= requestAnimationFrame(() => { this.marksFrame = null; this.drawMarks(); });
  }

  drawMarks() {
    const { marks, scan } = this;
    if (marks.width !== scan.width) marks.width = scan.width;
    if (marks.height !== scan.height) marks.height = scan.height;
    const ctx = marks.getContext("2d");
    ctx.setTransform(1, 0, 0, 1, 0, 0);
    ctx.clearRect(0, 0, marks.width, marks.height);
    if (!this.image || this.lost) return;
    const ratio = scan.width / (scan.clientWidth || 1);
    const look = this.look();
    for (const tile of this.#tiles()) {
      ctx.save();
      ctx.beginPath(); ctx.rect(...tile.box); ctx.clip();
      if (!this.tool) this.#drawCross(ctx, tile, ratio);          // under a brush or ruler it is in the way
      if (this.mask) this.#drawMask(ctx, tile, look, ratio);
      ctx.restore();
      this.#drawLetters(ctx, tile, ratio);
      const here = (line) => line.plane === tile.plane && line.index === this.index(tile.plane);
      for (const line of this.modelLines.filter(here)) this.#drawRuler(ctx, tile, line, ratio, true);
      for (const line of this.rulers.filter(here)) this.#drawRuler(ctx, tile, line, ratio, false);
      if (this.ghost?.plane === tile.plane) this.#drawGhost(ctx, tile, ratio);
      if (this.pointer?.plane === tile.plane) this.#drawBrush(ctx, tile, look, ratio);
    }
  }

  // Outlines and fills of the slice on screen; kept until the slice, the mask or the layers change.
  #prepare(plane, look) {
    const index = this.index(plane);
    const key = [index, this.maskVersion, look.labels.join(), look.stability].join("/");
    const known = this.slices[plane];
    if (known?.key === key) return known;
    const slice = slicePlane(this.mask.labels, this.mask.dims, plane, index);
    const shown = (look.layers ?? LAYERS).filter((l) => look.labels.includes(l.value));
    const outlines = shown.map((l) => ({ layer: l, lines: chainLines(contour(slice, l.value, INSET)) }));
    const colours = Object.fromEntries(shown.filter((l) => !l.hatch).map((l) => [l.value, [...l.rgb, 255 * (l.strength ?? 1)]]));
    const doubt = look.stability && this.stability ? slicePlane(this.stability.labels, this.stability.dims, plane, index) : null;
    return (this.slices[plane] = {
      key, outlines, width: slice.width, height: slice.height,
      hatched: shown.filter((l) => l.hatch).map((l) => ({ layer: l, runs: rowRuns(slice, l.value) })),
      fill: paint(slice, colours, known?.fill), doubt: doubt && paint(doubt, INSTABILITY, known?.doubt),
    });
  }

  #drawMask(ctx, tile, look, ratio) {
    const slice = this.#prepare(tile.plane, look);
    const sx = (tile.x1 - tile.x0) / slice.width, sy = (tile.y1 - tile.y0) / slice.height;
    ctx.save();
    ctx.imageSmoothingEnabled = false;
    ctx.setTransform(sx, 0, 0, sy, tile.x0, tile.y0);
    if (look.fill) { ctx.globalAlpha = look.fill; ctx.drawImage(slice.fill, 0, 0); ctx.globalAlpha = 1; }
    if (slice.doubt) ctx.drawImage(slice.doubt, 0, 0);
    ctx.restore();
    if (look.fill) for (const { layer, runs } of slice.hatched) this.#hatch(ctx, tile, layer, runs, [sx, sy], look.fill, ratio);
    ctx.lineCap = "round";
    const paths = slice.outlines.map(({ layer, lines }) => {
      const path = new Path2D();
      for (const line of lines) {
        path.moveTo(tile.x0 + line[0] * sx, tile.y0 + line[1] * sy);
        for (let i = 2; i < line.length; i += 2) path.lineTo(tile.x0 + line[i] * sx, tile.y0 + line[i + 1] * sy);
      }
      return { path, layer };
    });
    ctx.lineWidth = 3 * ratio;                     // a dark edge keeps the line readable on bright tissue
    ctx.strokeStyle = "rgba(0, 0, 0, 0.45)";
    for (const { path } of paths) ctx.stroke(path);
    ctx.lineWidth = 1.5 * ratio;
    for (const { path, layer } of paths) {
      ctx.strokeStyle = `rgb(${layer.rgb.join(",")})`;
      ctx.setLineDash(layer.hatch ? [5 * ratio, 4 * ratio] : []);
      ctx.stroke(path);
    }
    ctx.setLineDash([]);
  }

  // Diagonal stripes: a class that is recognised without its colour.
  #hatch(ctx, tile, layer, runs, [sx, sy], strength, ratio) {
    const path = new Path2D(), colour = layer.rgb.join(",");
    for (let i = 0; i < runs.length; i += 3) path.rect(tile.x0 + runs[i] * sx, tile.y0 + runs[i + 1] * sy, runs[i + 2] * sx, sy);
    ctx.fillStyle = `rgba(${colour}, ${0.3 * strength})`;
    ctx.fill(path);
    ctx.save();
    ctx.clip(path);
    ctx.strokeStyle = `rgba(${colour}, ${Math.min(1, 0.45 + strength)})`;
    ctx.lineWidth = 1.6 * ratio;
    const [left, top, width, height] = tile.box, gap = 7 * ratio;
    ctx.beginPath();
    for (let x = left - height; x < left + width; x += gap) { ctx.moveTo(x, top + height); ctx.lineTo(x + height, top); }
    ctx.stroke();
    ctx.restore();
  }

  // Where the other views cut through this one. Open in the middle, so it does not cover the place itself.
  #drawCross(ctx, tile, ratio) {
    const [left, top, width, height] = tile.box, gap = 14 * ratio;
    const [x, y] = this.#onScreen(tile, this.frac).map((v) => Math.floor(v / ratio) * ratio + ratio / 2);
    ctx.lineWidth = ratio;
    ctx.strokeStyle = "rgba(190, 203, 214, 0.5)";
    ctx.beginPath();
    ctx.moveTo(left, y); ctx.lineTo(x - gap, y); ctx.moveTo(x + gap, y); ctx.lineTo(left + width, y);
    ctx.moveTo(x, top); ctx.lineTo(x, y - gap); ctx.moveTo(x, y + gap); ctx.lineTo(x, top + height);
    ctx.stroke();
  }

  #drawLetters(ctx, tile, ratio) {
    const [left, right, top] = EDGE_LETTERS[tile.plane];
    const x = [tile.box[0], tile.box[0] + tile.box[2]], y = [tile.box[1], tile.box[1] + tile.box[3]];
    ctx.font = scaled(FONT, ratio);
    ctx.fillStyle = "rgba(152, 162, 171, 0.95)";
    ctx.textBaseline = "middle";
    ctx.textAlign = "left"; ctx.fillText(left, x[0] + 6 * ratio, (y[0] + y[1]) / 2);
    ctx.textAlign = "right"; ctx.fillText(right, x[1] - 6 * ratio, (y[0] + y[1]) / 2);
    ctx.textAlign = "center"; ctx.fillText(top, (x[0] + x[1]) / 2, y[0] + 12 * ratio);
  }

  #onScreen(tile, frac) {
    const { a, b } = PLANES[tile.plane];
    return [tile.x0 + frac[a] * (tile.x1 - tile.x0), tile.y0 + frac[b] * (tile.y1 - tile.y0)];
  }

  #drawRuler(ctx, tile, line, ratio, fromModel) {
    const p = this.#onScreen(tile, line.p), q = this.#onScreen(tile, line.q);
    const length = Math.hypot(q[0] - p[0], q[1] - p[1]);
    const across = length ? [(-(q[1] - p[1]) / length) * 5 * ratio, ((q[0] - p[0]) / length) * 5 * ratio] : [0, 0];
    const stroke = (width, colour) => {
      ctx.lineWidth = width * ratio;
      ctx.strokeStyle = colour;
      ctx.setLineDash(fromModel ? [6 * ratio, 4 * ratio] : []);
      ctx.beginPath(); ctx.moveTo(...p); ctx.lineTo(...q); ctx.stroke();
      ctx.setLineDash([]);
      ctx.beginPath();
      for (const end of [p, q]) { ctx.moveTo(end[0] - across[0], end[1] - across[1]); ctx.lineTo(end[0] + across[0], end[1] + across[1]); }
      ctx.stroke();
    };
    stroke(3.5, "rgba(0, 0, 0, 0.6)");
    stroke(1.5, PAPER);

    // The number stands just outside the end that is further right, so it never covers the tumour.
    const end = p[0] > q[0] ? p : q;
    const text = line.text ?? `${number(line.mm)} mm`;
    ctx.font = scaled(FONT, ratio);
    ctx.textAlign = "left"; ctx.textBaseline = "middle";
    const wide = ctx.measureText(text).width + 12 * ratio, high = 20 * ratio;
    const x = clamp(end[0] + 10 * ratio, 0, this.marks.width - wide), y = clamp(end[1] - high / 2, 0, this.marks.height - high);
    ctx.fillStyle = line.selected ? PAPER : "rgba(9, 11, 13, 0.88)";
    ctx.strokeStyle = PAPER; ctx.lineWidth = ratio;
    ctx.beginPath(); ctx.roundRect(x, y, wide, high, 4 * ratio); ctx.fill();
    if (!fromModel) ctx.stroke();
    ctx.fillStyle = line.selected ? "#0c0e10" : PAPER;
    ctx.fillText(text, x + 6 * ratio, y + high / 2 + ratio);
  }

  #drawBrush(ctx, tile, look, ratio) {
    if (this.tool !== "draw" || !look.brush) return;
    const [x, y] = this.#onScreen(tile, this.pointer.frac);
    const { a } = PLANES[tile.plane];
    const perMm = Math.abs(tile.x1 - tile.x0) / (this.dims[a] * this.image.pixDimsRAS[a + 1]);
    const ring = (width, colour) => {
      ctx.lineWidth = width * ratio; ctx.strokeStyle = colour;
      ctx.beginPath(); ctx.arc(x, y, Math.max(2 * ratio, (look.brush.size / 2) * perMm), 0, 2 * Math.PI); ctx.stroke();
    };
    ring(3.5, "rgba(0, 0, 0, 0.7)");
    ring(1.5, look.brush.colour);
  }

  // The same place as under the mouse on the scan beside this one.
  #drawGhost(ctx, tile, ratio) {
    const [x, y] = this.#onScreen(tile, this.ghost.frac);
    for (const [width, colour] of [[3.5, "rgba(0, 0, 0, 0.7)"], [1.5, PAPER]]) {
      ctx.lineWidth = width * ratio; ctx.strokeStyle = colour;
      ctx.beginPath();
      for (const [dx, dy] of [[1, 0], [-1, 0], [0, 1], [0, -1]]) { ctx.moveTo(x + 4 * dx * ratio, y + 4 * dy * ratio); ctx.lineTo(x + 11 * dx * ratio, y + 11 * dy * ratio); }
      ctx.stroke();
    }
  }

  // The ruler within 8 px of a pointer position, if any.
  rulerNear(hit) {
    const reach = 8 * (this.scan.width / this.scan.clientWidth);
    return this.rulers.find((r) => r.plane === hit.plane && r.index === hit.index &&
      distanceToSegment(hit.px, this.#onScreen(hit.tile, r.p), this.#onScreen(hit.tile, r.q)) < reach);
  }

  ruler(from, to) {
    const { axis } = PLANES[from.plane], q = [...to.frac];
    q[axis] = from.frac[axis];                    // both ends lie on the slice of the first click
    return { plane: from.plane, index: from.index, p: from.frac, q, mm: distance(this.mmOf(from.frac), this.mmOf(q)) };
  }
}

const scaled = (font, ratio) => font.replace("12px", `${12 * ratio}px`);

// A slice of label values as a small picture, one pixel per voxel.
function paint({ data, width, height }, colours, canvas) {
  canvas ??= document.createElement("canvas");
  canvas.width = width; canvas.height = height;
  const ctx = canvas.getContext("2d"), picture = ctx.createImageData(width, height);
  for (let i = 0; i < data.length; i++) {
    const colour = data[i] && colours[data[i]];
    if (colour) picture.data.set(colour, i * 4);
  }
  ctx.putImageData(picture, 0, 0);
  return canvas;
}
