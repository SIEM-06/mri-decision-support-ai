// The slice rail: a slim vertical slider beside the axial view that shows where the tumour is.
// Top of the rail = top of the head. Without a profile it is a plain slider.

import { LAYERS, number } from "./common.js";
import { clamp, railKey, railModel, stackSlices } from "./viewer-core.js";

const COLOUR = Object.fromEntries(LAYERS.map((l) => [l.value, `rgb(${l.rgb.join(",")})`]));

export class SliceRail {
  constructor(element, onSlice) {
    this.element = element;
    this.canvas = element.appendChild(document.createElement("canvas"));
    this.slices = 0;
    this.slice = 0;
    this.key = null;            // the slice "En büyük kesit" jumps to
    this.model = null;
    this.parts = [];            // [{ values: area per slice, colour }], stacked from the left
    this.onSlice = onSlice;
    Object.entries({ role: "slider", tabindex: "0", "aria-label": "Aksiyel kesit", "aria-orientation": "vertical" })
      .forEach(([name, value]) => element.setAttribute(name, value));

    element.addEventListener("pointerdown", (event) => {
      if (event.button !== 0) return;
      element.setPointerCapture(event.pointerId);
      this.#pick(event);
    });
    element.addEventListener("pointermove", (event) => { if (element.hasPointerCapture(event.pointerId)) this.#pick(event); });
    element.addEventListener("keydown", (event) => {
      if (event.ctrlKey || event.metaKey || event.altKey) return;
      const target = railKey(event.key, this.slice, this.slices, this.model);
      if (target === null) return;
      event.preventDefault();
      this.onSlice(target);
    });
    new ResizeObserver(() => this.draw()).observe(element);
  }

  setProfile(profile, slices, key = null) {
    this.slices = slices;
    this.model = railModel(profile, slices);
    const { enhancing, necrosis, edema } = this.model ?? {};
    this.parts = this.model ? [[enhancing, 4], [necrosis, 1], [edema, 2]].map(([values, label]) => ({ values, colour: COLOUR[label] })) : [];
    this.key = key ?? this.model?.peak ?? null;
    this.setSlice(this.slice);
  }

  // Any other areas per slice instead of the tumour layers (the change map).
  setParts(parts, key = null) {
    this.parts = parts;
    this.slices = parts[0].values.length;
    this.model = stackSlices(parts.map((p) => p.values));
    this.key = key;
    this.setSlice(this.slice);
  }

  setSlice(slice) {
    this.slice = this.slices ? clamp(slice, 0, this.slices - 1) : slice;      // before the profile is known: just remember it
    const area = this.model?.total[this.slice];
    const tumour = this.model === null ? "" : area >= 0.1 ? `, tümör ${number(area)} cm²` : area > 0 ? ", tümör 0,1 cm²'den küçük" : ", tümör yok";
    const set = (name, value) => this.element.setAttribute(name, value);
    set("aria-valuemin", 1);
    set("aria-valuemax", Math.max(1, this.slices));
    set("aria-valuenow", this.slice + 1);
    set("aria-valuetext", `Kesit ${this.slice + 1} / ${this.slices}${tumour}`);
    this.element.title = this.key === null ? "Aksiyel kesit" : `Aksiyel kesit · en büyük kesit ${this.key + 1}`;
    this.draw();
  }

  #pick(event) {
    const box = this.element.getBoundingClientRect();
    const share = 1 - (event.clientY - box.top) / box.height;
    this.onSlice(clamp(Math.floor(share * this.slices), 0, this.slices - 1));
  }

  draw() {
    const { canvas, element, slices, model } = this;
    const width = element.clientWidth, height = element.clientHeight, ratio = devicePixelRatio || 1;
    if (!width || !height || !slices) return;
    if (canvas.width !== Math.round(width * ratio)) canvas.width = Math.round(width * ratio);
    if (canvas.height !== Math.round(height * ratio)) canvas.height = Math.round(height * ratio);
    const ctx = canvas.getContext("2d");
    ctx.setTransform(ratio, 0, 0, ratio, 0, 0);
    ctx.clearRect(0, 0, width, height);
    const row = height / slices;
    const top = (z) => (slices - 1 - z) * row;
    const left = 1, room = width - 9;                 // bars grow from the left edge; the arrow has the rest

    ctx.fillStyle = "#15191d";
    ctx.fillRect(left, 0, room, height);
    if (model?.max > 0) {
      for (let z = model.first; z <= model.last; z++) {
        let x = left;
        for (const { values, colour } of this.parts) {
          const w = (values[z] / model.max) * room;
          ctx.fillStyle = colour;
          ctx.fillRect(x, top(z), w, row + 0.5);        // + 0.5: no hairline gaps between slices
          x += w;
        }
      }
    }
    if (this.key !== null) {                          // small arrow at the largest slice
      const y = top(this.key) + row / 2;
      ctx.fillStyle = "#ecefef";
      ctx.beginPath();
      ctx.moveTo(width - 6, y); ctx.lineTo(width, y - 4); ctx.lineTo(width, y + 4);
      ctx.fill();
    }
    const y = clamp(top(this.slice) + row / 2, 1.5, height - 1.5);
    ctx.fillStyle = "#000";
    ctx.fillRect(0, y - 2.5, width, 5);
    ctx.fillStyle = "#fff";
    ctx.fillRect(0, y - 1.5, width, 3);
  }
}
