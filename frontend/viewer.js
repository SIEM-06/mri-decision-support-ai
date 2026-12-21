// The image side of the workstation: wraps NiiVue (the WebGL NIfTI viewer) and the
// controls that drive it. Knows nothing about the panel; app.js calls it.

import { Niivue, SLICE_TYPE, SHOW_RENDER, MULTIPLANAR_TYPE } from "./vendor/niivue.js";

import { $, LAYERS, SEQUENCE_LABEL, number, state } from "./common.js";

export function syncControls() {
  for (const button of document.querySelectorAll("#sequence-control button"))
    button.setAttribute("aria-pressed", String(button.dataset.sequence === state.sequence));
  for (const button of document.querySelectorAll("#view-control button"))
    button.setAttribute("aria-pressed", String(button.dataset.view === state.view));
  for (const button of document.querySelectorAll("#verdict-control button"))
    button.setAttribute("aria-pressed", String(button.dataset.verdict === state.verdict));
  $("opacity").value = Math.round(state.opacity * 100);
  $("opacity-value").textContent = `${Math.round(state.opacity * 100)}%`;
}

// ---- viewer (NiiVue) -----------------------------------------------------
export const viewer = {
  nv: null,
  ready: null,

  message(text) {
    $("viewer-message").textContent = text;
    $("viewer-message").hidden = !text;
  },

  init() {
    if (this.ready) return this.ready;
    const probe = document.createElement("canvas").getContext("webgl2");
    if (!probe) {
      this.message("Bu tarayıcıda WebGL2 kapalı; görüntüler gösterilemiyor. Ölçümler sağdaki panelde.");
      return (this.ready = Promise.reject(new Error("WebGL2 yok")));
    }
    this.nv = new Niivue({
      backColor: [0, 0, 0, 1],
      crosshairColor: [0.93, 0.94, 0.94, 0.6],
      crosshairWidthUnit: "percent",
      crosshairWidth: 0.3,
      crosshairGap: 8,
      isRadiologicalConvention: true,     // patient's right on the left of the picture
      isColorbar: false,
      isOrientCube: false,
      multiplanarLayout: MULTIPLANAR_TYPE.GRID,
      multiplanarShowRender: SHOW_RENDER.NEVER,
      show3Dcrosshair: false,
      // NiiVue's own hotkeys (V: cycle views, C/P: clip planes) would fight ours; "" never matches.
      viewModeHotKey: "",
      clipPlaneHotKey: "",
      cycleClipPlaneHotKey: "",
    });
    this.nv.onLocationChange = (location) => this.readout(location);
    return (this.ready = this.nv.attachToCanvas($("gl")));
  },

  // Load one sequence plus the mask. `jumpTo` (mm) moves the crosshair after loading;
  // without it the current position is kept, so switching sequence stays on the same slice.
  async load(caseId, sequence, { jumpTo = null } = {}) {
    const token = ++state.loadToken;
    try { await this.init(); } catch { return; }
    this.message(`${SEQUENCE_LABEL[sequence]} yükleniyor`);
    const keep = jumpTo ? null : Array.from(this.nv.scene.crosshairPos);
    try {
      await this.nv.loadVolumes([
        { url: `/api/cases/${caseId}/volumes/${sequence}.nii.gz` },
        { url: `/api/cases/${caseId}/volumes/seg.nii.gz`, opacity: state.opacity },
      ]);
    } catch (error) {
      if (token === state.loadToken) this.message(`Görüntü yüklenemedi: ${error.message ?? error}`);
      return;
    }
    if (token !== state.loadToken) return;        // a newer load superseded this one
    this.applyLayers();
    this.setView(state.view);
    if (jumpTo) this.jump(jumpTo);
    else { this.nv.scene.crosshairPos = keep; this.nv.drawScene(); }
    this.message("");
  },

  // Colours per label value. A hidden layer gets alpha 0.
  applyLayers() {
    const mask = this.nv?.volumes[1];
    if (!mask) return;
    const table = { R: [0, 0, 0, 0, 0], G: [0, 0, 0, 0, 0], B: [0, 0, 0, 0, 0], A: [0, 0, 0, 0, 0], I: [0, 1, 2, 3, 4], labels: ["", "", "", "", ""] };
    for (const layer of LAYERS) {
      [table.R[layer.value], table.G[layer.value], table.B[layer.value]] = layer.rgb;
      table.A[layer.value] = state.visible[layer.value] && !state.maskOff ? 255 : 0;
      table.labels[layer.value] = layer.name;
    }
    mask.setColormapLabel(table);
    this.nv.updateGLVolume();
    $("mask-off-note").hidden = !state.maskOff;
  },

  setOpacity(value) {
    if (this.nv?.volumes[1]) this.nv.setOpacity(1, value);
  },

  setView(view) {
    if (!this.nv) return;
    const types = { multi: SLICE_TYPE.MULTIPLANAR, axial: SLICE_TYPE.AXIAL, coronal: SLICE_TYPE.CORONAL, sagittal: SLICE_TYPE.SAGITTAL };
    if (view === "multi") {
      // Big axial view on the left, coronal and sagittal stacked on the right.
      this.nv.setCustomLayout([
        { sliceType: SLICE_TYPE.AXIAL, position: [0, 0, 0.62, 1] },
        { sliceType: SLICE_TYPE.CORONAL, position: [0.62, 0, 0.38, 0.5] },
        { sliceType: SLICE_TYPE.SAGITTAL, position: [0.62, 0.5, 0.38, 0.5] },
      ]);
    } else {
      this.nv.clearCustomLayout();
    }
    this.nv.setSliceType(types[view]);
  },

  jump(mm) {
    if (!this.nv?.volumes.length) return;
    this.nv.scene.crosshairPos = this.nv.mm2frac(mm);
    this.nv.drawScene();
    this.nv.createOnLocationChange();             // refresh the readout for the new position
  },

  readout(location) {
    const base = this.nv.volumes[0];
    if (!base || !location) return;
    const slices = base.dimsRAS[3];
    const slice = Math.min(slices, Math.max(1, Math.round(location.frac[2] * (slices - 1)) + 1));
    $("readout-slice").textContent = `Aksiyel ${slice}/${slices}`;
    $("readout-mm").textContent = `${number(location.mm[0], 0)}, ${number(location.mm[1], 0)}, ${number(location.mm[2], 0)} mm`;
    const value = Math.round(location.values?.[1]?.value ?? 0);
    const layer = LAYERS.find((l) => l.value === value);
    const label = $("readout-label");
    label.textContent = layer ? layer.name : "";
    label.style.setProperty("--c", layer && state.visible[value] && !state.maskOff ? `rgb(${layer.rgb.join(",")})` : "transparent");
  },
};

// ---- viewer actions (shared by buttons and keyboard) ------------------------
export function setSequence(sequence) {
  if (!sequence || sequence === state.sequence) return;
  state.sequence = sequence;
  syncControls();
  viewer.load(state.caseId, sequence);
}

export function setView(view) {
  if (!view) return;
  state.view = view;
  syncControls();
  viewer.setView(state.view);
}

export function toggleMask() {
  state.maskOff = !state.maskOff;
  viewer.applyLayers();
}

export function jumpToLargest() {
  if (state.current?.analysis?.has_tumor) viewer.jump(state.current.analysis.key_mm);
}

