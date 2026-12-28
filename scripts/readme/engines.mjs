// a button and a moving figure for each engine
import { BOLD, END, GROUP, INK, ITALIC, MANY, MIDDLE, PALE, RUST, SOFT, TEAL, data, dice, line, n, picture, place, range, scale, text } from "./ink.mjs";

const W = 560, H = 400;
const LENGTH = 9, STILL = 0.4, SETTLED = 2.2, LEAVES = 7.8;
const percent = seconds => +(seconds / LENGTH * 100).toFixed(2);
const label = (x, y, words, more) => text(x, y, 17, words, more);

// dots blow in from all over, sit in their chart, then blow away again
function settle(dots, art) {
  const roll = dice(29);
  const css = [`circle,.s{animation:${LENGTH}s infinite}circle{animation-timing-function:cubic-bezier(.5,0,.2,1)}.s{animation-name:s;animation-timing-function:linear}`,
    `@keyframes s{0%,${percent(SETTLED - 0.9)}%{opacity:0}${percent(SETTLED - 0.3)}%,${percent(LEAVES)}%{opacity:1}${percent(LEAVES + 0.4)}%,to{opacity:0}}`];
  const drawn = dots.map((dot, i) => {
    const away = [20 + roll() * (W - 40), 70 + roll() * (H - 90), 1.5 + roll() * 3, roll() < 0.4 ? PALE : INK];
    css.push(`#d${i}{${place(dot)};animation-name:d${i}}@keyframes d${i}{0%,${percent(STILL + roll() * 0.5)}%,to{${place(away)}}${percent(SETTLED - roll() * 0.5)}%,${percent(LEAVES + roll() * 0.3)}%{${place(dot)}}}`);
    return `<circle id="d${i}" r="1"/>`;
  }).join("");
  return { css: css.join("\n"), art: `<g class="s">${art}</g>${drawn}` };
}

function biomarkers() {
  const roll = dice(5);
  const box = { x: 40, y: 90, w: 500, h: 250 };
  const every = data.genes.flatMap(gene => gene.values.map(([value]) => value));
  const at = scale(box, [0, 4], [Math.min(...every), Math.max(...every)]);
  const dots = [], marks = [];
  data.genes.forEach(({ name, values }, i) => {
    marks.push(label(at.x(i + 0.5), 372, name, MIDDLE));
    for (const group of [0, 1]) {
      const mine = values.filter(row => row[1] === group), middle = at.x(i + (group ? 0.7 : 0.3));
      for (const [value] of mine) dots.push([middle + (roll() - 0.5) * 34, at.y(value), 2.6, GROUP[group]]);
      const mean = at.y(mine.reduce((sum, [value]) => sum + value, 0) / mine.length);
      marks.push(`<line x1="${n(middle - 24)}" x2="${n(middle + 24)}" y1="${n(mean)}" y2="${n(mean)}" stroke="${INK}" stroke-width="3"/>`);
    }
  });
  const key = `<circle cx="380" cy="72" r="6" style="fill:${GROUP[0]}"/>${label(392, 78, "control")}<circle cx="470" cy="72" r="6" style="fill:${GROUP[1]}"/>${label(482, 78, "case")}`;
  const { css, art } = settle(dots, "");
  return { css, art: `${art}<g class="s">${key}${marks.join("")}</g>` };
}

function survival() {
  const box = { x: 130, y: 72, w: 400, h: 264 };
  const at = scale(box, [0.6, 1.7], [data.hazards.length - 0.5, -0.5]);
  const sure = row => row.p < 0.0001;
  const marks = data.hazards.map((row, i) => `<line x1="${n(at.x(row.low))}" x2="${n(at.x(row.high))}" y1="${n(at.y(i))}" y2="${n(at.y(i))}" stroke="${sure(row) ? RUST : PALE}" stroke-width="3"/>`
    + label(118, at.y(i) + 6, row.name, `${END}${sure(row) ? ` ${BOLD}` : ""}`)).join("");
  return settle(data.hazards.map((row, i) => [at.x(row.ratio), at.y(i), sure(row) ? 8 : 6, sure(row) ? RUST : SOFT]),
    marks + line(at.x(1), box.y - 6, at.x(1), box.y + box.h, 'stroke-dasharray="4 5"') + label(at.x(1) - 12, 366, "lower risk", `${END} ${ITALIC}`) + label(at.x(1) + 12, 366, "higher risk", ITALIC) + label(W / 2, 390, "grey ones could be chance", `${MIDDLE} ${ITALIC}`));
}

function microbiome() {
  const taxa = [...data.taxa].sort((a, b) => b.difference - a.difference);
  const box = { x: 30, y: 84, w: 500, h: 256 };
  const at = scale(box, [-0.5, taxa.length - 0.5], [-3.7, 3.7]);
  const colour = ({ difference, sure }) => sure ? GROUP[difference > 0 ? 1 : 0] : PALE;
  const stems = taxa.map((taxon, i) => `<line x1="${n(at.x(i))}" x2="${n(at.x(i))}" y1="${n(at.y(0))}" y2="${n(at.y(taxon.difference))}" stroke="${colour(taxon)}" stroke-width="3"/>`).join("");
  return settle(taxa.map((taxon, i) => [at.x(i), at.y(taxon.difference), 7, colour(taxon)]),
    stems + line(box.x, at.y(0), box.x + box.w, at.y(0)) + label(box.x + 250, 106, "more of it in cases", ITALIC) + label(box.x + 250, 332, "more of it in controls", `${END} ${ITALIC}`) + label(W / 2, 372, "grey ones could be chance", `${MIDDLE} ${ITALIC}`));
}

// the first demo image: the cells it found, then a ring round each with its size
function imaging() {
  const side = 300, zoom = side / 256, x0 = 30, y0 = 76;
  const cells = data.cells.map(([x, y, across, , area], i) => ({ x: x0 + x * zoom, y: y0 + y * zoom, r: across / 2 * zoom, area, i }));
  const biggest = [...cells].sort((a, b) => b.area - a.area)[0], smallest = [...cells].sort((a, b) => a.area - b.area)[0];
  const css = [`.r{stroke-dasharray:1;animation:${LENGTH}s infinite;stroke-dashoffset:0}`];
  const rings = cells.map(({ x, y, r, i }) => {
    const start = 0.8 + i * 0.16;
    css.push(`.r${i}{animation-name:r${i}}@keyframes r${i}{0%,${percent(start)}%{stroke-dashoffset:1}${percent(start + 0.5)}%,${percent(8.4)}%{stroke-dashoffset:0}${percent(8.9)}%,to{stroke-dashoffset:1}}`);
    return `<circle class="r r${i}" pathLength="1" cx="${n(x)}" cy="${n(y)}" r="${n(r + 4)}" fill="none" stroke="${GROUP[0]}" stroke-width="2.5"/>`;
  }).join("");
  const body = cells.map(({ x, y, r }) => `<circle cx="${n(x)}" cy="${n(y)}" r="${n(r)}" fill="#bfe3dc"/>`).join("");
  css.push(`.t{animation:t ${LENGTH}s infinite}@keyframes t{0%,${percent(4.6)}%{opacity:0}${percent(5.1)}%,${percent(8.4)}%{opacity:1}${percent(8.9)}%,to{opacity:0}}`);
  const fact = (y, big, small) => text(356, y, 38, big, BOLD) + label(356, y + 24, small);
  return { css: css.join("\n"), art: `<rect x="${x0}" y="${y0}" width="${side}" height="${side}" rx="6" fill="#12302f"/>${body}${rings}<g class="t">${fact(132, cells.length, "cells in this image")}${fact(222, Math.round(biggest.area), "µm², the largest")}${fact(312, Math.round(smallest.area), "µm², the smallest")}</g>` };
}

function proteins() {
  const at = scale({ x: 64, y: 100, w: 432, h: 226 }, [0, 1], [0, 1]);
  // only who is near whom means anything here, so each family is spread out enough to see its lines
  const { dots, links: pairs } = data.proteins;
  const near = (x, y) => dots.reduce((best, dot) => Math.hypot(dot[0] - x, dot[1] - y) < Math.hypot(best[0] - x, best[1] - y) ? dot : best);
  const spread = (x, y) => {
    const family = dots.filter(dot => dot[2] === near(x, y)[2]);
    const mean = k => family.reduce((sum, dot) => sum + dot[k], 0) / family.length;
    return [at.x(mean(0) + (x - mean(0)) * 2.6), at.y(mean(1) + (y - mean(1)) * 2.6)];
  };
  const links = pairs.map(([x1, y1, x2, y2]) => line(...spread(x1, y1), ...spread(x2, y2), 'opacity=".6"')).join("");
  return settle(dots.map(([x, y, family]) => [...spread(x, y), 8, MANY[family]]), links + label(W / 2, 384, "a line joins two that match", `${MIDDLE} ${ITALIC}`));
}

// two chains from the demo, one dot for each residue. the second turns until it lies over the first
function structures() {
  const size = 12.2, tilt = -0.42;
  const flat = ([x, y]) => [size * (x * Math.cos(tilt) - y * Math.sin(tilt)), size * (x * Math.sin(tilt) + y * Math.cos(tilt))];
  const chain = (points, colour) => {
    const spots = points.map(flat);
    return `<path d="M${spots.map(([x, y]) => `${n(x)} ${n(y)}`).join("L")}" fill="none" stroke="${colour}" stroke-width="2.5" stroke-linejoin="round" opacity=".55"/>`
      + spots.map(([x, y]) => `<circle cx="${n(x)}" cy="${n(y)}" r="5" fill="${colour}"/>`).join("");
  };
  const [first, second] = data.folds;
  const meet = "transform:translate(322px,206px)";
  const move = (name, away) => `.${name}{${meet};animation:${name} ${LENGTH}s infinite;animation-timing-function:cubic-bezier(.5,0,.2,1)}@keyframes ${name}{0%,${percent(0.8)}%,to{transform:${away}}${percent(3.2)}%,${percent(LEAVES)}%{${meet}}}`;
  const css = [move("a", "translate(220px,240px) scale(.6) rotate(-14deg)"), move("b", "translate(420px,235px) scale(.6) rotate(60deg)"),
    `.t{animation:t ${LENGTH}s infinite}@keyframes t{0%,${percent(3)}%{opacity:0}${percent(3.6)}%,${percent(LEAVES)}%{opacity:1}${percent(LEAVES + 0.4)}%,to{opacity:0}}`].join("\n");
  return { css, art: `<g class="a">${chain(first, TEAL)}</g><g class="b">${chain(second, GROUP[0])}</g><g class="t">${label(W / 2, 382, "1.26 angstroms apart on average, so they share a fold", `${MIDDLE} ${ITALIC}`)}</g>` };
}

function compounds() {
  const wide = W / data.cores.length;
  const dots = [], art = data.cores.map(({ count, bonds, letters }, i) => {
    const x = wide * (i + 0.5);
    for (const k of range(count)) dots.push([x + (k % 3 - 1) * 24, 236 - Math.floor(k / 3) * 24, 9, MANY[i]]);
    return line(x - 40, 256, x + 40, 256) + `<g transform="translate(${n(x - 45)} 276) scale(.6)"><path d="${bonds}" fill="none" stroke="${INK}" stroke-width="3"/><path d="${letters}" fill="${INK}"/></g>` + label(x, 372, count, `${MIDDLE} ${BOLD}`);
  }).join("");
  return settle(dots, art);
}

// how many of the papers used each word, before and after
function papers() {
  const box = { x: 120, y: 104, w: 300, h: 220 };
  const at = scale(box, [0, 1], [0, 1]);
  const words = [["imaging", TEAL], ["array", GROUP[0]]];
  const dots = words.flatMap(([word, colour]) => {
    const [, before, after] = data.terms.find(([term]) => term === word);
    return range(60).map(i => [at.x(i / 59), at.y(before + (after - before) * i / 59), i % 59 ? 3 : 8, colour]);
  });
  const ends = label(108, at.y(1) + 6, "array", `${END} ${BOLD}`) + label(108, at.y(0) + 6, "imaging", `${END} ${BOLD}`) + label(434, at.y(1) + 6, "imaging, 5 of 5", BOLD) + label(434, at.y(0) + 6, "array, 0 of 5", BOLD);
  return settle(dots, ends + line(box.x, 340, box.x + box.w, 340) + label(box.x, 366, "2015", MIDDLE) + label(box.x + box.w, 366, "2016", MIDDLE));
}

export const ENGINES = [
  { slug: "biomarkers", name: "Biomarkers", ask: "Which genes differ?", says: "Four genes that differ between the groups", draw: biomarkers, alt: "Four genes, with a dot for every sample. The average for cases sits above or below the average for controls each time." },
  { slug: "survival", name: "Survival", ask: "How long does it take?", says: "One gene stands out for higher risk", draw: survival, alt: "Eleven genes and how much each raises or lowers the risk. Only SYN00042 stands out clearly." },
  { slug: "microbiome", name: "Microbiome", ask: "Which microbes changed?", says: "Ten microbes stand out", draw: microbiome, alt: "Twenty-five microbes, from most raised in cases to most raised in controls. Ten are coloured because the change is unlikely to be chance." },
  { slug: "imaging", name: "Imaging", ask: "What is in the picture?", says: "Every cell found, ringed and measured", draw: imaging, alt: "A made-up microscope image. A ring is drawn round each of 22 cells, then the largest and smallest are given in square microns." },
  { slug: "proteins", name: "Protein sequences", ask: "Which ones are related?", says: "Twenty proteins sort into five families", draw: proteins, alt: "Twenty dots gather into five small groups of four, joined by lines." },
  { slug: "structures", name: "Protein structures", ask: "Do they fold alike?", says: "Two proteins, laid one over the other", draw: structures, alt: "Two folded protein chains slide together and turn until one lies over the other." },
  { slug: "compounds", name: "Compounds", ask: "What do they share?", says: "Thirty-six compounds, five shared cores", draw: compounds, alt: "Thirty-six dots stack into five piles, each above a drawing of the chemical core those compounds share." },
  { slug: "papers", name: "Research papers", ask: "Which words are rising?", says: "One word rises as another fades", draw: papers, alt: "Between 2015 and 2016 the word imaging goes from none of the papers to all of them, and the word array does the opposite." },
];

export const figure = engine => {
  const { css, art } = engine.draw();
  return picture({ w: W, h: H, title: engine.alt, css, art: text(30, 46, 26, engine.says, BOLD) + art });
};

const ICONS = {
  biomarkers: [[14, 20, 1], [18, 30, 1], [12, 36, 1], [34, 12, 0], [38, 22, 0], [32, 28, 0]],
  survival: [[8, 8, 1], [16, 18, 1], [24, 27, 1], [34, 32, 1], [44, 35, 1], [20, 9, 0], [30, 16, 0], [42, 21, 0]],
  microbiome: [[8, 8, 1], [17, 14, 1], [26, 20, 1], [35, 32, 0], [44, 38, 0]],
  imaging: [[12, 14, 1, 6], [34, 10, 1, 4], [40, 32, 1, 7], [18, 36, 1, 4]],
  proteins: [[10, 10, 1], [18, 12, 1], [12, 18, 1], [38, 30, 0], [44, 36, 0], [36, 38, 0]],
  structures: [[8, 30, 1], [14, 20, 1], [22, 16, 1], [30, 22, 1], [36, 32, 1], [44, 28, 1], [12, 34, 0], [18, 24, 0], [26, 21, 0], [34, 27, 0], [42, 36, 0]],
  compounds: [[25, 6, 1], [39, 14, 1], [39, 30, 1], [25, 38, 1], [11, 30, 1], [11, 14, 0]],
  papers: [[8, 36, 1], [17, 29, 1], [26, 22, 1], [35, 15, 1], [44, 8, 1], [8, 8, 0], [44, 36, 0]],
};

// narrow enough to sit beside GitHub's little triangle on a phone
export const button = ({ slug, name, ask }) => picture({
  w: 286, h: 66, title: name,
  art: `<rect x=".75" y=".75" width="284.5" height="64.5" rx="9.5" fill="none" stroke="${PALE}" stroke-width="1.5"/><g transform="translate(10 11)">${ICONS[slug].map(([x, y, group, r = 3.6]) => `<circle cx="${x}" cy="${y}" r="${r}" fill="${GROUP[group]}"/>`).join("")}</g>`
    + text(70, 29, 20, name, BOLD) + `<text x="70" y="51" font-size="16" fill="${SOFT}">${ask}</text><path d="M254 29l8 8 8-8" fill="none" stroke="${INK}" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"/>`,
});
