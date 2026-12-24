// The strip above the two aligned scans of a change map: which region, what the three classes mean (and hide or
// show them), the finding in one sentence, new foci to jump to. Only builds the elements; viewer.js decides what happens.

import { CHANGE_LAYERS, MAPS, changeSentence } from "./change-core.js";
import { el } from "./common.js";
import { volumeText } from "./format.js";

// A small sample of how a class is drawn. Stripes and a dashed edge for "küçülen", as in the pictures.
export function classSample(layer) {
  const sample = el("i", { className: `class-sample${layer.hatch ? " is-striped" : ""}`, "aria-hidden": "true" });
  sample.style.setProperty("--c", layer.rgb.join(","));
  sample.style.setProperty("--a", layer.strength ?? 0.9);
  return sample;
}

export function changeHeader(result, on) {
  const regions = Object.keys(MAPS).filter((region) => result.regions?.[region]);
  const region = el("div", { className: "segmented", role: "group", "aria-label": "Haritadaki bölge" },
    ...regions.map((r) => el("button", { type: "button", "data-region": r }, MAPS[r].name)));
  region.addEventListener("click", (e) => { if (e.target.dataset.region) on.region(e.target.dataset.region); });

  const classes = el("div", { className: "class-toggles", role: "group", "aria-label": "Haritada gösterilen sınıflar" },
    ...CHANGE_LAYERS.map((layer) => {
      const button = el("button", { type: "button", "data-class": layer.value, title: `${layer.about}. Gizlemek ya da göstermek için tıkla.` },
        classSample(layer), el("span", {}, layer.name), el("span", { className: "num" }));
      button.addEventListener("click", () => on.toggle(layer.value));
      return button;
    }));

  const sentence = el("p", { className: "change-sentence", role: "status" });
  const foci = el("span", { className: "chips" }, ...(result.new_foci ?? []).map((focus, i) => {
    const button = el("button", { type: "button", "aria-label": `Yeni odak ${i + 1}, ${volumeText(focus.volume_cm3)} cm³: oraya git` },
      `Yeni odak ${i + 1} · ${volumeText(focus.volume_cm3)} cm³`);
    button.addEventListener("click", () => on.focus(focus));
    return button;
  }));
  const blink = el("button", { type: "button", className: "btn btn-small", title: "Sağdaki görüntüyü aynı yerde önceki çekimle değiştir; art arda basınca fark göze çarpar (B)" });
  blink.addEventListener("click", on.blink);

  const header = el("div", { className: "change-head" },
    el("div", { className: "change-row" }, region, classes, blink),
    el("div", { className: "change-row change-finding" }, sentence, foci));

  // Bring the strip in line with what is shown.
  const sync = ({ region: shown, visible, blinking, three }) => {
    for (const button of region.children) button.setAttribute("aria-pressed", String(button.dataset.region === shown));
    for (const button of classes.children) {
      const layer = CHANGE_LAYERS.find((l) => l.value === Number(button.dataset.class));
      button.setAttribute("aria-pressed", String(Boolean(visible[layer.value])));
      button.querySelector(".num").textContent = volumeText(result.regions[shown][layer.key]);
    }
    const { below, near, title, text } = changeSentence(result, shown);
    if (sentence.dataset.region !== shown) {           // spoken when the region changes, not at every redraw
      sentence.dataset.region = shown;
      sentence.classList.toggle("is-below", Boolean(below || near));
      sentence.replaceChildren(el("strong", {}, title), " ", text);
    }
    blink.textContent = blinking ? "Sonrakine dön" : "Öncekini göster";
    blink.hidden = three;
  };
  return { element: header, sync };
}
