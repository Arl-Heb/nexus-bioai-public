// draws the pictures in the README. needs Node 20 or newer, and nothing installed:
//   node scripts/readme.mjs
// GitHub doesn't run scripts in a README, so everything that moves is css inside a picture.
// readme/figures.json holds rows from the results of `uv run nexus demo`. the research papers
// come from the made-up ones in tests/scientific/test_literature.py, as the demo has none.
import { mkdirSync, writeFileSync } from "node:fs";
import { ENGINES, button, figure } from "./readme/engines.mjs";
import { PHONE, WIDE, hero } from "./readme/hero.mjs";

const save = (name, svg) => writeFileSync(new URL(`../docs/readme/${name}.svg`, import.meta.url), svg);

mkdirSync(new URL("../docs/readme", import.meta.url), { recursive: true });
save("dots", hero(WIDE));
save("m-dots", hero(PHONE));
for (const engine of ENGINES) {
  save(engine.slug, figure(engine));
  save(`${engine.slug}-button`, button(engine));
}
