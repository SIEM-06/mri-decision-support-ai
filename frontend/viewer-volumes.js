// The scans of one open case in memory. Every file is fetched and decoded once; switching back to a
// sequence reuses the decoded volume, together with the contrast window the user gave it.

import { NVImage } from "./vendor/niivue.js";

import { SEQUENCES } from "./common.js";

// Prefetching must not compete with what the user is looking at.
const whenIdle = (work) => (window.requestIdleCallback ? requestIdleCallback(work, { timeout: 1500 }) : setTimeout(work, 300));

export class CaseVolumes {
  // ``base``: where the files are; another address than the case's own for a change map.
  constructor(caseId, { base = `/api/cases/${caseId}/volumes`, missing = [] } = {}) {
    this.caseId = caseId;
    this.base = base;
    this.missing = missing;             // sequences this case was analysed without
    this.pending = new Map();           // file name -> promise of the decoded volume
    this.abort = new AbortController();
  }

  get closed() { return this.abort.signal.aborted; }

  // One of the four scans, as a NiiVue image.
  sequence(name) { return this.#once(name, () => this.#image(name)); }

  // A label map in RAS order: { image, labels, dims, spacing }. `key` tells two saves of one file apart.
  mask(name, key = name) {
    return this.#once(key, async () => {
      const image = await this.#image(name);
      return {
        image,
        labels: Uint8Array.from(image.img2RAS()),
        dims: image.dimsRAS.slice(1, 4),
        spacing: Array.from(image.pixDimsRAS.slice(1, 4)),
      };
    });
  }

  // Load the other sequences one after the other while nothing else happens.
  prefetch() {
    const next = () => {
      const name = this.closed ? null : SEQUENCES.find((s) => !this.pending.has(s) && !this.missing.includes(s));
      if (name) this.sequence(name).then(() => whenIdle(next), () => {});
    };
    whenIdle(next);
  }

  // The case was closed: stop downloads and let go of about 20 MB per sequence.
  dispose() {
    this.abort.abort();
    this.pending.clear();
  }

  #once(key, load) {
    if (!this.pending.has(key)) {
      const promise = load();
      promise.catch(() => { if (this.pending.get(key) === promise) this.pending.delete(key); });   // a failed load may be tried again
      this.pending.set(key, promise);
    }
    return this.pending.get(key);
  }

  async #image(name) {
    const file = `${name}.nii.gz`;
    const response = await fetch(`${this.base}/${file}`, { signal: this.abort.signal });
    if (!response.ok) throw new Error(`${file} sunucudan alınamadı (${response.status}).`);
    return NVImage.new(await response.arrayBuffer(), file, "gray", 1);
  }
}
