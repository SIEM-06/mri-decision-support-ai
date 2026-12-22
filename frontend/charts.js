// The two charts of the panel, drawn as plain SVG: volumes over time, and the test Dice of every test patient.
// The arithmetic (where a point goes) is in format.js, where it is tested.
//
// Neither chart uses the mask colours: "Tüm tümör" and "Çekirdek" are not the same thing as the
// edema and necrosis layers, so giving them those colours would say something wrong.

import { $, el } from "./common.js";
import { REGION_NAME, dateTr, number, stripOffsets, timelineGeometry, visibleLabels } from "./format.js";

function svg(tag, attributes = {}, ...children) {
  const node = document.createElementNS("http://www.w3.org/2000/svg", tag);
  for (const [key, value] of Object.entries(attributes)) node.setAttribute(key, value);
  node.append(...children);
  return node;
}

// ---- tooltip (one for the whole page) --------------------------------------
function showTooltip(target, title, rows) {
  const tip = $("tooltip");
  tip.replaceChildren(el("p", {}, title), ...rows.map(([name, value]) =>
    el("div", {}, el("strong", { className: "num" }, value), el("span", {}, name))));
  tip.hidden = false;
  const at = target.getBoundingClientRect(), box = tip.getBoundingClientRect();
  const left = Math.min(innerWidth - box.width - 8, Math.max(8, at.left + at.width / 2 - box.width / 2));
  const above = at.top - box.height - 8;
  tip.style.transform = `translate(${left}px, ${above > 8 ? above : at.bottom + 8}px)`;
}
export const hideTooltip = () => { $("tooltip").hidden = true; };

// ---- volumes over time -------------------------------------------------------
// left/right leave room for the first and last value beside the grid lines and the scale.
const SIZE = { left: 14, right: 46, rowHeight: 40, rowGap: 44, top: 38 };
const GRID_LEFT = 0, SCALE_WIDTH = 28;

// A corrected study is a diamond, the model's own drawing a dot: shape, not colour, says which.
function mark(study, x, y) {
  return study.source === "corrected"
    ? svg("path", { class: "mark mark-corrected", d: `M${x} ${y - 6}l6 6l-6 6l-6-6z` })
    : svg("circle", { class: "mark", cx: x, cy: y, r: 4 });
}

export function timelineChart(studies, currentId, width) {
  const g = timelineGeometry(studies, { width, ...SIZE });
  const chart = svg("svg", { width, height: g.bottom + 38, class: "chart", role: "group", "aria-label": "Hacimlerin zaman içindeki değeri" });

  for (const row of g.rows) {
    chart.append(
      svg("text", { x: GRID_LEFT, y: row.top - 24, class: "chart-title" }, REGION_NAME[row.region]),
      svg("line", { x1: GRID_LEFT, x2: width - SCALE_WIDTH, y1: row.top, y2: row.top, class: "grid" }),
      svg("line", { x1: GRID_LEFT, x2: width - SCALE_WIDTH, y1: row.bottom, y2: row.bottom, class: "axis" }),
      svg("text", { x: width - SCALE_WIDTH + 6, y: row.top + 4, class: "tick" }, number(row.max, row.max < 1 ? 1 : row.max % 1 ? 1 : 0)),
      svg("text", { x: width - SCALE_WIDTH + 6, y: row.bottom + 4, class: "tick" }, "0"),
    );
  }
  for (const gap of g.modelBreaks)
    chart.append(svg("line", { x1: gap.x, x2: gap.x, y1: SIZE.top, y2: g.bottom, class: "model-break" }));

  for (const row of g.rows) {
    // Straight links between neighbours only; none across a change of model.
    for (let i = 1; i < studies.length; i++) {
      if (g.modelBreaks.some((gap) => gap.after === i - 1)) continue;
      chart.append(svg("line", { x1: g.x[i - 1], y1: row.y[i - 1], x2: g.x[i], y2: row.y[i], class: "link" }));
    }
  }
  const labels = visibleLabels(g.x, 66, [studies.findIndex((s) => s.id === currentId)]);
  const last = studies.length - 1;

  studies.forEach((study, i) => {
    const isCurrent = study.id === currentId;
    // Each study is a link, so it can be reached and opened with the keyboard as well.
    const group = svg("a", { href: `#/vaka/${study.id}`, class: isCurrent ? "study is-current" : "study",
      "aria-label": `${dateTr(study.study_date)}, ${study.name}: ` + g.rows.map((r) => `${REGION_NAME[r.region]} ${number(study.volumes_cm3[r.region])} cm³`).join(", ") });
    const near = g.x.map((x) => Math.abs(x - g.x[i])).filter((d) => d > 0);
    const reach = Math.max(12, Math.min(24, ...near.map((d) => d / 2)));      // easy to hit, without covering a neighbour
    group.append(svg("rect", { x: g.x[i] - reach, y: SIZE.top - 8, width: reach * 2, height: g.bottom - SIZE.top + 30, class: "hit" }),
      svg("line", { x1: g.x[i], x2: g.x[i], y1: SIZE.top, y2: g.bottom, class: "hair" }));
    for (const row of g.rows) {
      group.append(mark(study, g.x[i], row.y[i]));
      // Only the ends carry numbers; the tooltip and the table have the rest.
      if (i === 0 || (i === last && g.x[last] - g.x[0] >= 60)) {
        const anchor = i === 0 ? "start" : "end";
        group.append(svg("text", { x: g.x[i] + (i === 0 ? -5 : 5), y: row.y[i] - 9, class: "value", "text-anchor": anchor }, number(study.volumes_cm3[row.region])));
      }
    }
    if (labels.includes(i)) {
      const anchor = i === 0 && last > 0 ? "start" : i === last && last > 0 ? "end" : "middle";
      const x = g.x[i] + (anchor === "start" ? -5 : anchor === "end" ? 5 : 0);
      group.append(svg("text", { x, y: g.bottom + 18, class: "date", "text-anchor": anchor },
        (study.warnings?.length ? "△ " : "") + dateTr(study.study_date)));
    } else if (study.warnings?.length) {
      // No room for its date, but the warning must not disappear with it: one line lower.
      group.append(svg("text", { x: g.x[i], y: g.bottom + 33, class: "date", "text-anchor": "middle" }, "△"));
    }
    const open = () => showTooltip(group.querySelector(".hit"), `${dateTr(study.study_date)} · ${study.name}`, [
      ...g.rows.map((r) => [REGION_NAME[r.region], `${number(study.volumes_cm3[r.region])} cm³`]),
    ]);
    for (const type of ["pointerenter", "focus"]) group.addEventListener(type, open);
    for (const type of ["pointerleave", "blur", "click"]) group.addEventListener(type, hideTooltip);
    chart.append(group);
  });
  return chart;
}

// ---- test Dice, one dot per test patient ----------------------------------------
const DOT = 4;

export function stripPlot(name, region, width) {
  const plot = width - DOT;
  const spots = stripOffsets(region.values, { width: plot, size: DOT + 0.6 });
  const deepest = Math.max(...spots.map((s) => Math.abs(s.level)));
  const middle = 12 + deepest * (DOT + 0.6), height = middle * 2;
  const at = (dice) => DOT / 2 + dice * plot;
  const chart = svg("svg", { width, height, class: "chart strip", role: "img",
    "aria-label": `${name}: ${region.values.length} test hastasının Dice değerleri. Ortalama ${number(region.mean, 2)}.` },
    svg("line", { x1: 0, x2: width, y1: middle, y2: middle, class: "grid" }),
    svg("line", { x1: at(0.5), x2: at(0.5), y1: 0, y2: height, class: "reference" }),
    ...spots.map((s) => svg("circle", { cx: DOT / 2 + s.x, cy: middle + s.level * (DOT + 0.6), r: DOT / 2, class: "dot" })),
    // The 95 % interval of the mean, and the mean itself.
    svg("line", { x1: at(region.ci95[0]), x2: at(region.ci95[1]), y1: height - 3, y2: height - 3, class: "interval" }),
    svg("line", { x1: at(region.mean), x2: at(region.mean), y1: height - 9, y2: height, class: "mean" }));

  // The dots are tiny, so the nearest one answers wherever the pointer is.
  const ring = svg("circle", { r: DOT / 2 + 2, class: "ring", visibility: "hidden" });
  chart.append(ring);
  chart.addEventListener("pointermove", (event) => {
    const box = chart.getBoundingClientRect();
    const px = event.clientX - box.left, py = event.clientY - box.top;
    let best = 0, distance = Infinity;
    spots.forEach((s, i) => {
      const d = Math.hypot(DOT / 2 + s.x - px, middle + s.level * (DOT + 0.6) - py);
      if (d < distance) { best = i; distance = d; }
    });
    ring.setAttribute("cx", DOT / 2 + spots[best].x);
    ring.setAttribute("cy", middle + spots[best].level * (DOT + 0.6));
    ring.setAttribute("visibility", "visible");
    showTooltip(ring, "Bir test hastası", [[name, number(region.values[best], 2)]]);
  });
  chart.addEventListener("pointerleave", () => { ring.setAttribute("visibility", "hidden"); hideTooltip(); });
  return chart;
}
