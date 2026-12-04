// Usage: node render.mjs figures/<name>.mjs [out-dir]   (docs: out-dir = figures)
// Docs embed the pair: <img className="block dark:hidden" src=".../<name>-light.svg"/> and <img className="hidden dark:block" src=".../<name>-dark.svg"/>.
// Writes <name>.svg (fonts embedded, translucent, light/dark aware), <name>-light.svg / <name>-dark.svg
// (one theme each, for hosts that switch themes with a class instead of prefers-color-scheme) and 2x PNG previews for every figure the module exports.
import fs from "node:fs";
import path from "node:path";
import { pathToFileURL } from "node:url";
import puppeteer from "puppeteer-core";

const [mod, outDir = "out"] = process.argv.slice(2);
const { figures } = await import(pathToFileURL(path.resolve(mod)).href);
fs.mkdirSync(outDir, { recursive: true });

const chrome = [process.env.CHROME_PATH, "/usr/bin/google-chrome", "/usr/bin/chromium", "/usr/bin/chromium-browser",
  "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
  "/Applications/Chromium.app/Contents/MacOS/Chromium"].find((p) => p && fs.existsSync(p));
if (!chrome) {
  console.error("Chrome not found. Set CHROME_PATH, or install one: npx @puppeteer/browsers install chrome@stable");
  process.exit(1);
}
const browser = await puppeteer.launch({ executablePath: chrome, args: ["--no-sandbox"] });
const page = await browser.newPage();

// <name>.svg: translucent, follows light/dark on its own. <name>-light.png / <name>-dark.png: previews on each theme's paper.
for (const [name, build] of Object.entries(figures)) {
  const fig = build();
  const svg = fig.toSVG();
  fs.writeFileSync(path.join(outDir, `${name}.svg`), svg);
  const [, w, h] = svg.match(/viewBox="0 0 (\d+) (\d+)"/).map(Number);
  await page.setViewport({ width: w, height: h, deviceScaleFactor: 2 });
  for (const theme of ["light", "dark"]) {
    fs.writeFileSync(path.join(outDir, `${name}-${theme}.svg`), fig.toSVG({ theme }));
    await page.setContent(`<html><body style="margin:0">${fig.toSVG({ background: "paper", theme })}</body></html>`);
    await page.evaluate(() => document.fonts.ready);
    await page.screenshot({ path: path.join(outDir, `${name}-${theme}.png`), clip: { x: 0, y: 0, width: w, height: h } });
  }
  console.log("wrote", name);
}
await browser.close();
