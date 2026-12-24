// The 3D view: a glass brain with the tumour inside, for orientation only. Own small WebGL2 renderer,
// because surfaces built from the mask show the shape far better than NiiVue's volume rendering of it.
//
// Surfaces are drawn from the inside out. For each one the depth is written first and the colour second,
// so only its nearest layer is blended and no sorting of triangles is needed.

import { CHANGE_LAYERS } from "./change-core.js";
import { LAYERS } from "./common.js";
import { blur, boundingBox, clamp, cropField, halve, surfaceNets, vertexNormals } from "./viewer-core.js";

const VERTEX = `#version 300 es
in vec3 position; in vec3 normal;
uniform mat3 turn; uniform vec3 centre; uniform vec2 zoom;
out vec3 n; out vec3 p;
void main() {
  p = turn * (position - centre);
  n = turn * normal;
  gl_Position = vec4(p.x * zoom.x, p.y * zoom.y, -p.z * 0.004, 1.0);
}`;

// Two soft lights that turn with the viewer, plus a brighter rim where the surface curves away.
const FRAGMENT = `#version 300 es
precision highp float;
in vec3 n; in vec3 p;
uniform vec3 colour; uniform float alpha; uniform float rim; uniform float stripes;
out vec4 result;
void main() {
  // Bands across the body, a fixed distance apart in mm: a class that is recognised without its colour.
  if (stripes > 0.0 && fract((p.x + p.y) / stripes) > 0.6) discard;
  vec3 m = normalize(n);
  float facing = clamp(m.z, 0.0, 1.0);
  float light = 0.42 + 0.55 * max(dot(m, normalize(vec3(-0.45, 0.65, 0.7))), 0.0) + 0.12 * max(dot(m, normalize(vec3(0.8, -0.2, 0.3))), 0.0);
  float shine = pow(max(dot(m, normalize(vec3(-0.25, 0.45, 1.0))), 0.0), 40.0);
  float edge = pow(1.0 - facing, 2.2);
  float a = clamp(alpha + rim * edge + 0.25 * shine, 0.0, 1.0);
  result = vec4((colour * light + 0.18 * shine) * a, a);
}`;

const rgb = (value) => LAYERS.find((l) => l.value === value).rgb.map((v) => v / 255);
// Inside out. The whole-tumour shell stands for the edema: its outer surface is the tumour's outline.
const PARTS = [
  { label: 1, keep: (v) => (v === 1 ? 1 : 0), colour: rgb(1), alpha: 1, rim: 0 },
  { label: 4, keep: (v) => (v === 4 ? 1 : 0), colour: rgb(4), alpha: 0.72, rim: 0.28 },
  { label: 2, keep: (v) => (v > 0 ? 1 : 0), colour: rgb(2), alpha: 0.34, rim: 0.5 },
];
// The change map, inside out: what stayed, what is new (solid), what is gone (an open, striped shell).
export const CHANGE_PARTS = CHANGE_LAYERS.map(({ value, rgb: colour, hatch }) => ({
  label: value, keep: (v) => (v === value ? 1 : 0), colour: colour.map((v) => v / 255), rim: hatch ? 0.3 : 0,
  alpha: hatch ? 0.62 : 1, stripes: hatch ? 3.6 : 0, order: hatch ? 2 : 1,
})).sort((a, b) => a.order - b.order);
const BRAIN = { label: 0, colour: [0.82, 0.87, 0.92], alpha: 0.2, rim: 0.55 };
const START = { yaw: 0.6, pitch: 0.28 };

export class Surface3D {
  // `onLost`: called when the graphics card drops the picture; after that only a reload brings it back.
  constructor(canvas, letters, onLost) {
    this.canvas = canvas;
    this.letters = letters;                      // element that receives the direction letters
    this.meshes = [];
    this.visible = { 1: true, 2: true, 4: true };
    this.side = 1;
    Object.assign(this, START);
    this.gl = canvas.getContext("webgl2", { antialias: true, premultipliedAlpha: true });
    if (!this.gl) throw new Error("WebGL2 yok");
    this.#program();
    this.#listen();
    this.lost = false;
    canvas.addEventListener("webglcontextlost", () => {
      this.lost = true;
      canvas.style.visibility = "hidden";         // the browser paints a lost canvas white
      letters.hidden = true;
      onLost();
    });
    new ResizeObserver(() => this.requestDraw()).observe(canvas);
  }

  // `scan`: intensities of one sequence in RAS order, `mask`: { labels, dims, spacing }.
  // `parts`: which labels become which surface.
  setScene(scan, mask, parts = PARTS) {
    if (this.lost) return;
    this.clear();
    const { labels, dims, spacing } = mask;
    const mm = (surface, dimsStep, origin) => {
      const { positions } = surface;
      for (let i = 0; i < positions.length; i += 3)
        for (let k = 0; k < 3; k++) positions[i + k] = ((positions[i + k] + origin[k]) * dimsStep + (dimsStep - 1) / 2) * spacing[k];
      return surface;
    };
    for (const part of parts) {
      const box = boundingBox(labels, dims, part.keep);
      if (!box) continue;
      const crop = cropField(labels, dims, box, part.keep);
      this.#upload(part, mm(surfaceNets(blur(crop.field, crop.dims, 2), crop.dims, 0.42), 1, crop.origin));
    }
    const half = halve(scan, dims);
    const box = boundingBox(half.field, half.dims, (v) => v > 0);
    this.centre = dims.map((n, k) => (n * spacing[k]) / 2);
    this.size = dims.map((n, k) => n * spacing[k]);
    if (box) {
      const level = tissueLevel(half.field);
      const crop = cropField(half.field, half.dims, box, (v) => Math.min(v / level, 1.6));
      this.#upload(BRAIN, mm(surfaceNets(blur(crop.field, crop.dims, 1), crop.dims, 0.62), 2, crop.origin));
      this.centre = [0, 1, 2].map((k) => (box[0][k] + box[1][k] + 1) * spacing[k]);
      this.size = [0, 1, 2].map((k) => 2 * (box[1][k] - box[0][k] + 1) * spacing[k]);
    }
    // Start on the side where the tumour lies.
    const tumour = boundingBox(labels, dims, (v) => v > 0);
    this.side = tumour && ((tumour[0][0] + tumour[1][0]) / 2) * spacing[0] < this.centre[0] ? -1 : 1;
    this.reset();
  }

  reset() { this.yaw = START.yaw * this.side; this.pitch = START.pitch; this.requestDraw(); }
  turn(yaw, pitch) { this.yaw += yaw; this.pitch = clamp(this.pitch + pitch, -1.5, 1.5); this.requestDraw(); }
  setVisible(visible) { this.visible = { ...visible }; this.requestDraw(); }

  clear() {
    for (const mesh of this.meshes) {
      this.gl.deleteVertexArray(mesh.vao);
      mesh.buffers.forEach((b) => this.gl.deleteBuffer(b));
    }
    this.meshes = [];
  }

  requestDraw() { this.frame ??= requestAnimationFrame(() => { this.frame = null; this.draw(); }); }

  // Patient directions as seen by the viewer: rows are screen right, screen up, towards the viewer.
  #axes() {
    const [cy, sy, cp, sp] = [Math.cos(this.yaw), Math.sin(this.yaw), Math.cos(this.pitch), Math.sin(this.pitch)];
    // Yaw 0 looks at the face: the patient's left (-x) is on the right of the picture.
    return [[-cy, sy, 0], [-sp * sy, -sp * cy, cp], [cp * sy, cp * cy, sp]];
  }

  draw() {
    const { gl, canvas } = this, ratio = devicePixelRatio || 1;
    const width = Math.round(canvas.clientWidth * ratio), height = Math.round(canvas.clientHeight * ratio);
    if (this.lost || !width || !height || !this.meshes.length) return;
    if (canvas.width !== width) canvas.width = width;
    if (canvas.height !== height) canvas.height = height;
    const [right, up, near] = this.#axes();
    const longest = Math.max(...this.size);                                    // the head fills the area, also when turned
    const pixelsPerMm = Math.min((0.88 * width) / longest, (1.8 * height) / (this.size[2] + longest));
    const zoom = [(2 * pixelsPerMm) / width, (2 * pixelsPerMm) / height];
    gl.viewport(0, 0, width, height);
    gl.clearColor(0, 0, 0, 1);
    gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
    gl.enable(gl.DEPTH_TEST);
    gl.enable(gl.BLEND);
    gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_ALPHA);
    gl.useProgram(this.program);
    const at = this.uniforms;
    gl.uniformMatrix3fv(at.turn, false, [right[0], up[0], near[0], right[1], up[1], near[1], right[2], up[2], near[2]]);
    gl.uniform3fv(at.centre, this.centre);
    gl.uniform2fv(at.zoom, zoom);
    for (const mesh of this.meshes) {
      if (mesh.part.label && !this.visible[mesh.part.label]) continue;
      gl.uniform3fv(at.colour, mesh.part.colour);
      gl.uniform1f(at.alpha, mesh.part.alpha);
      gl.uniform1f(at.rim, mesh.part.rim);
      gl.uniform1f(at.stripes, mesh.part.stripes ?? 0);
      gl.bindVertexArray(mesh.vao);
      gl.colorMask(false, false, false, false);
      gl.depthFunc(gl.LESS);
      gl.drawElements(gl.TRIANGLES, mesh.count, gl.UNSIGNED_INT, 0);
      gl.colorMask(true, true, true, true);
      gl.depthFunc(gl.EQUAL);
      gl.drawElements(gl.TRIANGLES, mesh.count, gl.UNSIGNED_INT, 0);
    }
    gl.bindVertexArray(null);
    this.#placeLetters([right, up, near], zoom);
  }

  #placeLetters([right, up, near], zoom) {
    const reach = Math.max(...this.size) * 0.55;
    for (const letter of this.letters.children) {
      const direction = { R: [1, 0, 0], L: [-1, 0, 0], A: [0, 1, 0], P: [0, -1, 0], S: [0, 0, 1], I: [0, 0, -1] }[letter.textContent];
      const dot = (axis) => axis[0] * direction[0] + axis[1] * direction[1] + axis[2] * direction[2];
      const x = clamp(50 + 50 * dot(right) * reach * zoom[0], 2, 98), y = clamp(50 - 50 * dot(up) * reach * zoom[1], 3, 92);
      letter.style.left = `${x}%`;
      letter.style.top = `${y}%`;
      // Pointing at or away from the viewer it would sit in the middle of the picture: fade it out.
      letter.style.opacity = String(clamp(1.6 - 2 * Math.abs(dot(near)), 0, 1));
    }
  }

  #listen() {
    const { canvas } = this;
    let last = null;
    canvas.addEventListener("pointerdown", (event) => {
      if (event.button !== 0) return;
      last = [event.clientX, event.clientY];
      canvas.setPointerCapture(event.pointerId);
      canvas.focus({ preventScroll: true });
    });
    canvas.addEventListener("pointermove", (event) => {
      if (!last) return;
      this.turn((event.clientX - last[0]) * 0.008, (event.clientY - last[1]) * 0.008);
      last = [event.clientX, event.clientY];
    });
    for (const type of ["pointerup", "pointercancel"]) canvas.addEventListener(type, () => { last = null; });
    canvas.addEventListener("dblclick", () => this.reset());
  }

  #program() {
    const { gl } = this;
    const program = gl.createProgram();
    for (const [type, source] of [[gl.VERTEX_SHADER, VERTEX], [gl.FRAGMENT_SHADER, FRAGMENT]]) {
      const shader = gl.createShader(type);
      gl.shaderSource(shader, source);
      gl.compileShader(shader);
      gl.attachShader(program, shader);
    }
    gl.linkProgram(program);
    if (!gl.getProgramParameter(program, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(program) || "3B çizici başlatılamadı.");
    this.program = program;
    this.uniforms = Object.fromEntries(["turn", "centre", "zoom", "colour", "alpha", "rim", "stripes"].map((name) => [name, gl.getUniformLocation(program, name)]));
  }

  #upload(part, { positions, indices }) {
    const { gl } = this;
    const vao = gl.createVertexArray(), buffers = [gl.createBuffer(), gl.createBuffer(), gl.createBuffer()];
    gl.bindVertexArray(vao);
    [["position", positions], ["normal", vertexNormals(positions, indices)]].forEach(([name, data], i) => {
      const place = gl.getAttribLocation(this.program, name);
      gl.bindBuffer(gl.ARRAY_BUFFER, buffers[i]);
      gl.bufferData(gl.ARRAY_BUFFER, data, gl.STATIC_DRAW);
      gl.enableVertexAttribArray(place);
      gl.vertexAttribPointer(place, 3, gl.FLOAT, false, 0, 0);
    });
    gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, buffers[2]);
    gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, indices, gl.STATIC_DRAW);
    gl.bindVertexArray(null);
    this.meshes.push({ part, vao, buffers, count: indices.length });
  }
}

// A typical brain intensity of this scan (median of the non-zero voxels, from a sample).
function tissueLevel(field) {
  const sample = [];
  for (let i = 0; i < field.length; i += 7) if (field[i] > 0) sample.push(field[i]);
  sample.sort((a, b) => a - b);
  return sample[sample.length >> 1] || 1;
}
