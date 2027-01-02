// rua-sketch: hand-drawn diagrams in the RUA site's style.
// Strokes come from rough.js (the sketch engine Excalidraw is built on); colours, type and paper
// come from the RUA site (hud-monorepo/frontend/sites/rua/app/globals.css).
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import rough from "roughjs";

const here = path.dirname(fileURLToPath(import.meta.url));

// ---------- colour ----------
// OKLCH -> sRGB hex, so tokens can be copied from globals.css as written.
function oklch(L, C, h) {
  const hr = (h * Math.PI) / 180;
  const a = C * Math.cos(hr), b = C * Math.sin(hr);
  const l_ = L + 0.3963377774 * a + 0.2158037573 * b;
  const m_ = L - 0.1055613458 * a - 0.0638541728 * b;
  const s_ = L - 0.0894841775 * a - 1.291485548 * b;
  const l = l_ ** 3, m = m_ ** 3, s = s_ ** 3;
  const lin = [
    4.0767416621 * l - 3.3077115913 * m + 0.2309699292 * s,
    -1.2684380046 * l + 2.6097574011 * m - 0.3413193965 * s,
    -0.0041960863 * l - 0.7034186147 * m + 1.707614701 * s,
  ];
  const enc = (x) => {
    x = Math.min(1, Math.max(0, x));
    const v = x <= 0.0031308 ? 12.92 * x : 1.055 * x ** (1 / 2.4) - 0.055;
    return Math.round(v * 255).toString(16).padStart(2, "0");
  };
  return "#" + lin.map(enc).join("");
}

// RUA theme tokens, straight from globals.css. Figures use CSS variables, so one SVG follows light or dark.
const LIGHT = {
  paper: oklch(0.992, 0.005, 85), ink: oklch(0.2, 0.012, 60), muted: oklch(0.42, 0.03, 60),
  cyan: oklch(0.46, 0.13, 232), pink: oklch(0.52, 0.21, 355), amber: oklch(0.53, 0.13, 62),
  purple: oklch(0.5, 0.17, 320), green: oklch(0.5, 0.1, 165), yellow: oklch(0.6, 0.13, 95), fillA: 0.12, frameA: 0.05, grainA: 0.35,
};
const DARK = {
  paper: oklch(0.165, 0.019, 322.12), ink: oklch(0.985, 0, 0), muted: oklch(0.711, 0.019, 323.02),
  cyan: oklch(0.86, 0.15, 205), pink: oklch(0.72, 0.26, 345), amber: oklch(0.77, 0.16, 70),
  purple: oklch(0.72, 0.15, 320), green: oklch(0.75, 0.12, 165), yellow: oklch(0.88, 0.16, 98), fillA: 0.16, frameA: 0.06, grainA: 0.2,
};
export const PALETTES = { light: LIGHT, dark: DARK };
const vars = (P) => Object.entries(P).map(([k, v]) => `--${k}: ${v};`).join(" ");
// Light by default; dark when the OS asks (works for <img>), or when the host page or the svg says so (inline use).
const THEME_CSS = `
svg { ${vars(LIGHT)} }
@media (prefers-color-scheme: dark) { svg { ${vars(DARK)} } }
[data-theme="light"] svg, svg.light { ${vars(LIGHT)} }
[data-theme="dark"] svg, svg.dark { ${vars(DARK)} }
`;

export const C = Object.fromEntries(Object.keys(LIGHT).map((k) => [k, `var(--${k})`]));

// Roles: the same thing is the same colour in every figure.
export const ROLE = {
  model: C.purple,       // the LLM / VLM (trace viewer's "model side")
  environment: C.green,  // simulator or real world (trace viewer's "env side")
  interface: C.pink,     // our interface, the hero of most figures
  controller: C.amber,   // low-level controller (System 0)
  robot: C.ink,
  action: C.ink,         // commands flowing toward the robot
  observation: C.cyan,   // observations flowing back to the model
};

// ---------- type ----------
const font = (f) => fs.readFileSync(path.join(here, "fonts", f)).toString("base64");
const FONT_CSS = `
@font-face { font-family: Apfel; src: url(data:font/woff2;base64,${font("apfel-grotezk-latin-400-normal.woff2")}); }
@font-face { font-family: Lora; font-weight: 500; src: url(data:font/woff2;base64,${font("lora-latin-500-normal.woff2")}); }
@font-face { font-family: Lora; font-style: italic; src: url(data:font/woff2;base64,${font("lora-latin-400-italic.woff2")}); }
@font-face { font-family: GeistMono; src: url(data:font/woff2;base64,${font("GeistMono-Regular.woff2")}); }
.title { font-family: Lora; font-weight: 500; }
.note  { font-family: Lora; font-style: italic; }
.label { font-family: Apfel; }
.mono  { font-family: GeistMono; letter-spacing: 0.02em; }
`;
const FONT_BLOCK = `/*fonts*/${FONT_CSS}/*/fonts*/`;

// ---------- canvas ----------
export function figure(width, height, { seed = 7 } = {}) {
  const gen = rough.generator();
  const items = [];
  let s = seed;
  const opts = (o) => ({ roughness: 1.1, bowing: 0.8, strokeWidth: 2, seed: s++, ...o });
  // rough.js drops dash settings in toPaths, so dashes are applied here.
  // Fills are the part's own colour at low opacity (var --fillA / --frameA), so figures sit on any background.
  const draw = (drawable, dash, alpha) =>
    gen.toPaths(drawable).map((p) =>
      `<path d="${p.d}" stroke="${p.stroke}" stroke-width="${p.strokeWidth}" fill="${p.fill || "none"}"` +
      (alpha ? ` style="fill-opacity: var(${alpha})" filter="url(#grain)"` : "") +
      ` stroke-linecap="round" stroke-linejoin="round"${dash ? ` stroke-dasharray="${dash.join(" ")}"` : ""}/>`).join("");

  const roundRect = (x, y, w, h, r) =>
    `M${x + r} ${y} H${x + w - r} Q${x + w} ${y} ${x + w} ${y + r} V${y + h - r} Q${x + w} ${y + h} ${x + w - r} ${y + h} H${x + r} Q${x} ${y + h} ${x} ${y + h - r} V${y + r} Q${x} ${y} ${x + r} ${y} Z`;

  const api = {
    C, ROLE,

    // A box for a thing: a pale grained fill in its colour, a double pen line, a name and an optional mono subtitle.
    box(x, y, w, h, name, color, { sub, r = 14, fs = 26, dash } = {}) {
      items.push(draw(gen.path(roundRect(x, y, w, h, r), opts({ fill: color, fillStyle: "solid", stroke: "none", roughness: 0.4 })), null, "--fillA"));
      // Excalidraw-like pen: double stroke, roughness 1.3, bowing 1.2, vertices pinned so corners don't overshoot. Dashed boxes use one stroke.
      items.push(draw(gen.path(roundRect(x, y, w, h, r), opts({ stroke: color, strokeWidth: 1.9, roughness: 1.3, bowing: 1.2, preserveVertices: true, disableMultiStroke: !!dash })), dash));
      const lines = sub ? sub.split("\n") : [];
      const cy = y + h / 2 + fs * 0.35 - lines.length * 11;
      api.text(x + w / 2, cy, name, { cls: "label", size: fs, color: C.ink, anchor: "middle" });
      lines.forEach((l, i) => api.text(x + w / 2, cy + 26 + i * 19, l, { cls: "mono", size: 14, color, anchor: "middle" }));
    },

    // A frame that groups things (harness, environment): dashed, very pale, label on its top edge.
    frame(x, y, w, h, name, color, { r = 22 } = {}) {
      items.push(draw(gen.path(roundRect(x, y, w, h, r), opts({ fill: color, fillStyle: "solid", stroke: "none", roughness: 0.6 })), null, "--frameA"));
      items.push(draw(gen.path(roundRect(x, y, w, h, r), opts({ stroke: color, strokeWidth: 1.6, roughness: 1, preserveVertices: true, disableMultiStroke: true })), [9, 8]));
      api.text(x + 22, y - 12, name, { cls: "mono", size: 15, color, upper: true });
    },

    // A curved arrow. bend > 0 bows to the left of the direction of travel.
    arrow(x1, y1, x2, y2, { color = C.ink, label, labelColor, bend = 0, dash, labelDy = -12, labelDx = 0, width = 2, head = true } = {}) {
      const mx = (x1 + x2) / 2, my = (y1 + y2) / 2;
      const dx = x2 - x1, dy = y2 - y1, len = Math.hypot(dx, dy);
      const cx = mx - (dy / len) * bend, cy = my + (dx / len) * bend;
      items.push(draw(gen.path(`M${x1} ${y1} Q${cx} ${cy} ${x2} ${y2}`, opts({ stroke: color, strokeWidth: width, roughness: 0.9 })), dash));
      // arrowhead along the curve's end tangent
      const tx = x2 - cx, ty = y2 - cy, tl = Math.hypot(tx, ty);
      const ux = tx / tl, uy = ty / tl, L = 13, W = 6.5;
      const hx = x2 - ux * L, hy = y2 - uy * L;
      if (head) items.push(draw(gen.linearPath([[hx - uy * W, hy + ux * W], [x2, y2], [hx + uy * W, hy - ux * W]], opts({ stroke: color, strokeWidth: width, roughness: 0.6 }))));
      if (label) {
        const lx = (mx + cx) / 2 + labelDx, ly = (my + cy) / 2 + labelDy;
        api.text(lx, ly, label, { cls: "mono", size: 14, color: labelColor || color, anchor: "middle", halo: true });
      }
    },

    // A smooth curve through the given points (Catmull-Rom), e.g. a trajectory through keyframes.
    curve(points, { color = C.ink, dash, width = 2.5 } = {}) {
      const p = [points[0], ...points, points[points.length - 1]];
      let d = `M${p[1][0]} ${p[1][1]}`;
      for (let i = 1; i < p.length - 2; i++) {
        const [a, b, c, e] = [p[i - 1], p[i], p[i + 1], p[i + 2]];
        d += ` C${b[0] + (c[0] - a[0]) / 6} ${b[1] + (c[1] - a[1]) / 6} ${c[0] - (e[0] - b[0]) / 6} ${c[1] - (e[1] - b[1]) / 6} ${c[0]} ${c[1]}`;
      }
      items.push(draw(gen.path(d, opts({ stroke: color, strokeWidth: width, roughness: 0.9 })), dash));
    },

    text(x, y, s, { cls = "label", size = 20, color = C.ink, anchor = "start", upper = false, halo = false } = {}) {
      const t = upper ? s.toUpperCase() : s;
      const esc = t.replace(/&/g, "&amp;").replace(/</g, "&lt;");
      const haloAttr = halo ? ` paint-order="stroke" stroke="${C.paper}" stroke-width="6" stroke-linejoin="round"` : "";
      items.push(`<text class="${cls}" x="${x}" y="${y}" font-size="${size}" fill="${color}" text-anchor="${anchor}"${haloAttr}>${esc}</text>`);
    },

  };

  // background: "none" (translucent, sits on any page) or "paper" (opaque, the theme's paper colour).
  api.toSVG = ({ background = "none", theme } = {}) => `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 ${width} ${height}" width="${width}" height="${height}"${theme ? ` class="${theme}"` : ""}>
<defs><style>${THEME_CSS}${FONT_BLOCK}</style>
<filter id="grain" x="0" y="0" width="100%" height="100%">
  <feTurbulence type="fractalNoise" baseFrequency="0.85" numOctaves="2" seed="3" stitchTiles="stitch" result="noise"/>
  <feColorMatrix in="noise" values="0 0 0 0 0.5  0 0 0 0 0.5  0 0 0 0 0.5  0 0 0 0.6 0" result="speck"/>
  <feComposite in="speck" in2="SourceGraphic" operator="in" result="grain"/>
  <feBlend in="grain" in2="SourceGraphic" mode="overlay"/>
</filter></defs>
${background === "paper" ? `<rect width="100%" height="100%" fill="var(--paper)"/>` : ""}
${items.join("\n")}
</svg>`;
  return api;
}
