// colours, words and moving dots shared by every picture in the README
import { readFileSync } from "node:fs";

const here = name => new URL(name, import.meta.url);
export const data = JSON.parse(readFileSync(here("figures.json")));

// the same colours the project's own figures use (nexus/figures/palette.py)
export const TEAL = "#0e6f68", OCHRE = "#d08b14", RUST = "#a33a10";
export const INK = "#1d2b36", SOFT = "#4a5a65", PALE = "#a9b4ba", PAPER = "#f1f4f1";
export const MANY = ["#0072b2", "#d55e00", "#009e73", "#cc79a7", "#e69f00"];
export const GROUP = [OCHRE, TEAL];

export const n = value => +value.toFixed(1);
export const range = count => Array.from({ length: count }, (_, i) => i);

// the same "random" numbers every time, so running this twice changes nothing
export function dice(seed) {
  return () => (seed = seed * 16807 % 2147483647) / 2147483647;
}

export const text = (x, y, size, words, more = "") => `<text x="${n(x)}" y="${n(y)}" font-size="${size}" fill="${INK}" ${more}>${words}</text>`;
export const line = (x1, y1, x2, y2, more = "") => `<line x1="${n(x1)}" y1="${n(y1)}" x2="${n(x2)}" y2="${n(y2)}" stroke="${INK}" stroke-width="1.3" ${more}/>`;
export const MIDDLE = 'text-anchor="middle"', END = 'text-anchor="end"', ITALIC = 'font-style="italic"', BOLD = 'font-weight="700"';

// a box to draw in, and where a value lands inside it
export const scale = ({ x, y, w, h }, [left, right], [bottom, top]) => ({
  x: value => x + (value - left) / (right - left) * w,
  y: value => y + h - (value - bottom) / (top - bottom) * h,
});

export const place = ([x, y, r, colour]) => `transform:translate(${n(x)}px,${n(y)}px) scale(${n(r)});fill:${colour}`;

const font = (file, style) => `@font-face{font-family:Stix;font-style:${style};font-weight:400 700;src:url(data:font/woff2;base64,${readFileSync(here(file)).toString("base64")}) format("woff2")}`;

export function picture({ w, h, title, art, css = "" }) {
  const fonts = font("stix.woff2", "normal") + (art.includes(ITALIC) ? font("stix-italic.woff2", "italic") : "");
  return `<svg xmlns="http://www.w3.org/2000/svg" width="${w}" height="${h}" viewBox="0 0 ${w} ${h}" role="img">
<title>${title}</title>
<style>${fonts}
text{font-family:Stix,serif}
${css}
@media(prefers-reduced-motion:reduce){*{animation:none!important}}</style>
<rect width="${w}" height="${h}" rx="10" fill="${PAPER}"/>
${art}
</svg>
`;
}
