// the picture at the top: 500 dots that drift, then settle into one chart after another
import { BOLD, END, GROUP, INK, ITALIC, MIDDLE, PALE, RUST, SOFT, data, dice, line, n, picture, place, range, scale, text } from "./ink.mjs";

const DOTS = 500;
const DRIFT = 1.8, MOVE = 1.5, LAG = 0.5, HOLD = 2.7;
const TURN = MOVE + LAG + HOLD;

export const WIDE = { w: 1200, h: 640, box: { x: 500, y: 70, w: 640, h: 470 } };
export const PHONE = { w: 600, h: 860, box: { x: 70, y: 330, w: 485, h: 400 }, phone: true };

// charts with fewer points than dots get several dots on each point
const share = points => range(DOTS).map(i => points[Math.floor(i * points.length / DOTS)]);

function charts({ box, phone }) {
  const size = phone ? 21 : 19;
  const right = box.x + box.w, bottom = box.y + box.h, centre = box.x + box.w / 2;
  const label = (x, y, words, more) => text(x, y, size, words, more);
  const under = words => label(centre, bottom + 32, words, `${MIDDLE} ${ITALIC}`);
  const side = words => `<text transform="translate(${box.x - 16} ${box.y + box.h / 2}) rotate(-90)" font-size="${size}" fill="${INK}" ${MIDDLE} ${ITALIC}>${words}</text>`;
  const axes = line(box.x, bottom, right, bottom) + line(box.x, box.y, box.x, bottom);

  const samples = () => {
    const at = scale(box, [-0.17, 0.17], [-0.155, 0.14]);
    return {
      say: ["Two groups of", "samples pull apart."], note: ["Microbiome engine,", "80 samples"],
      dots: share(data.samples.map(([x, y, group]) => [at.x(x), at.y(y), phone ? 6 : 7.2, GROUP[group]])),
      art: axes + under("the closer two dots are, the more alike")
        + label(at.x(-0.1), box.y + 4, "control", `${MIDDLE} ${BOLD}`) + label(at.x(0.1), box.y + 4, "case", `${MIDDLE} ${BOLD}`),
    };
  };

  const features = () => {
    const at = scale(box, [-1.35, 1], [-0.06, 2.2]);
    const cut = at.y(-Math.log10(0.05));
    const [big, small] = phone ? [8, 3.6] : [9, 4.2];
    return {
      say: ["Six genes out of", "500 stand out."], note: ["Biomarker engine,", "120 samples"],
      dots: data.features.map(([x, y, sure]) => [at.x(x), at.y(y), sure ? big : small, sure ? RUST : PALE]),
      art: axes + side("strength of evidence")
        + line(box.x, cut, right, cut, 'stroke-dasharray="5 6"') + label(right, cut + size + 5, "below this line, not sure enough", `${END} ${ITALIC}`)
        + label(box.x, bottom + 32, "lower in cases", ITALIC) + label(right, bottom + 32, "higher in cases", `${END} ${ITALIC}`),
    };
  };

  // one dot for each cell, cases stacked upwards and controls downwards
  const areas = () => {
    const [low, high, step] = [14, 78, 2];
    const columns = (high - low) / step, pitch = box.w / columns, rise = phone ? 9.6 : 11.6;
    const zero = box.y + box.h * 0.6, tall = {};
    const dots = data.areas.map(([area, group]) => {
      const column = Math.min(columns - 1, Math.max(0, Math.floor((area - low) / step)));
      const key = `${group}-${column}`;
      tall[key] = (tall[key] ?? 0) + 1;
      return [box.x + (column + 0.5) * pitch, zero + (group ? -1 : 1) * tall[key] * rise - 2, Math.min(pitch * 0.44, 6.2), GROUP[group]];
    });
    return {
      say: ["355 cells, each", "one measured."], note: ["Imaging engine,", "12 images"], dots: share(dots),
      art: line(box.x, zero, right, zero) + under("small to large")
        + label(right, zero - rise * 4 - 14, "case", `${END} ${BOLD}`) + label(right, zero + rise * 4 + 24, "control", `${END} ${BOLD}`),
    };
  };

  // both curves, walked along at an even pace
  const survival = () => {
    const at = scale(box, [0, 60], [0, 1.02]);
    const walk = group => {
      const path = [];
      for (const [time, left] of data.survival.filter(row => row[2] === group)) {
        if (path.length) path.push([at.x(time), path.at(-1)[1]]);
        path.push([at.x(time), at.y(left)]);
      }
      const steps = path.slice(1).map(([x, y], i) => Math.hypot(x - path[i][0], y - path[i][1]));
      const whole = steps.reduce((sum, step) => sum + step, 0);
      return range(DOTS / 2).map(i => {
        let gone = whole * i / (DOTS / 2 - 1), k = 0;
        while (k < steps.length - 1 && gone > steps[k]) gone -= steps[k++];
        const part = steps[k] ? Math.min(1, gone / steps[k]) : 0;
        const [[x1, y1], [x2, y2]] = [path[k], path[k + 1]];
        return [x1 + (x2 - x1) * part, y1 + (y2 - y1) * part, phone ? 2.6 : 3, GROUP[group]];
      });
    };
    return {
      say: ["One group stays", "well for longer."], note: ["Survival engine,", "200 samples"], dots: [...walk(1), ...walk(0)],
      art: axes + side("still well") + under("five years")
        + label(at.x(27), at.y(0.26) - 14, "control", BOLD) + label(at.x(27), at.y(0.18) + 31, "case", BOLD),
    };
  };

  return [samples(), features(), areas(), survival()];
}

export function hero(layout) {
  const { w, h, box, phone } = layout;
  const roll = dice(11);
  const list = charts(layout);
  const length = DRIFT + list.length * TURN + MOVE + LAG;
  const settles = i => DRIFT + i * TURN + MOVE + LAG, leaves = i => settles(i) + HOLD;
  const percent = seconds => +(seconds / length * 100).toFixed(2);

  const mess = range(DOTS).map(() => {
    const x = box.x - (phone ? 30 : 10) + roll() * (box.w + (phone ? 45 : 40));
    const y = box.y - (phone ? 0 : 30) + roll() * (box.h + (phone ? 40 : 60));
    const way = roll() * 2 * Math.PI, far = 16 + roll() * 30;
    const look = [2 + roll() * roll() * 6, roll() < 0.25 ? PALE : roll() < 0.35 ? "#5c6d78" : INK];
    return { from: [x, y, ...look], to: [x + Math.cos(way) * far, y + Math.sin(way) * far, ...look] };
  });
  // dots swap places roughly left to right, so a move looks like a drift and not a scramble
  const inOrder = (items, across) => items.map(item => [across(item) + (roll() - 0.5) * (phone ? 160 : 240), item]).sort((a, b) => a[0] - b[0]).map(pair => pair[1]);
  const start = inOrder(mess, dot => dot.from[0]);
  const stops = list.map(chart => inOrder(chart.dots, dot => dot[0]));

  const css = [`circle,.s{animation:${length}s infinite}circle{animation-timing-function:cubic-bezier(.6,0,.25,1)}.s{animation-timing-function:linear}`];
  const dots = range(DOTS).map(i => {
    const keys = stops.map((dots, k) => `${percent(settles(k) - roll() * LAG)}%,${percent(leaves(k) + roll() * LAG)}%{${place(dots[i])}}`).join("");
    css.push(`#d${i}{${place(stops[1][i])};animation-name:d${i}}@keyframes d${i}{0%,to{${place(start[i].from)}}${percent(DRIFT + roll() * LAG)}%{${place(start[i].to)}}${keys}}`);
    return `<circle id="d${i}" r="1"/>`;
  }).join("");

  const FADE = 0.45, EARLY = 1.25;
  css.push(`.s0{animation-name:s0}@keyframes s0{0%,${percent(DRIFT)}%{opacity:1}${percent(DRIFT + FADE)}%,${percent(length - 0.5)}%{opacity:0}to{opacity:1}}`);
  list.forEach((_, i) => css.push(`.s${i + 1}{animation-name:s${i + 1}}@keyframes s${i + 1}{0%,${percent(settles(i) - EARLY)}%{opacity:0}${percent(settles(i) - EARLY + FADE)}%,${percent(leaves(i))}%{opacity:1}${percent(leaves(i) + FADE)}%,to{opacity:0}}`));

  const [left, top, big, small] = phone ? [40, 165, 40, 23] : [56, 300, 42, 22];
  const words = ({ say, note }) => say.map((part, i) => text(left, top + i * big * 1.16, big, part)).join("")
    + (phone ? [note.join(" ")] : note).map((part, i) => `<text x="${left}" y="${n(top + big * 1.16 + 42 + i * small * 1.35)}" font-size="${small}" fill="${SOFT}">${part}</text>`).join("");
  const stage = (i, art) => `<g class="s s${i}"${i === 2 ? "" : ' opacity="0"'}>${art}</g>`;

  const art = text(left - 2, phone ? 82 : 122, phone ? 58 : 62, "NEXUS BioAI", `${BOLD} letter-spacing="-.5"`)
    + stage(0, words({ say: ["It starts as a", "pile of numbers."], note: ["Research data,", "before NEXUS"] }))
    + list.map((chart, i) => stage(i + 1, words(chart) + chart.art)).join("")
    + `<g>${dots}</g>`
    + `<text x="${left}" y="${phone ? 830 : 596}" font-size="${phone ? 20 : 18}" ${ITALIC} fill="${SOFT}">Drawn from its own made-up demo data.</text>`;
  return picture({ w, h, art, css: css.join("\n"), title: "NEXUS BioAI. Five hundred ink dots drift like a pile of numbers, then settle into one chart after another: two groups of samples, six genes that stand out, 355 measured cells and two survival curves." });
}
