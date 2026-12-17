// Iterative improvement page: the reset loop, and which score and recording each try gets.
// Narrow canvases and large labels, so the text stays readable at the docs' column width.
import { figure } from "../sketch.mjs";

// A box with its name and up to two mono lines under it, larger than box()'s own subtitle.
function card(f, x, y, w, h, name, color, lines = []) {
  f.box(x, y, w, h, "", color);
  const top = y + h / 2 + 9 - lines.length * 12;
  f.text(x + w / 2, top, name, { size: 26, anchor: "middle" });
  lines.forEach((l, i) => f.text(x + w / 2, top + 28 + i * 22, l, { cls: "mono", size: 17, color, anchor: "middle" }));
}

function triesLoop() {
  const f = figure(1000, 420, { seed: 11 });
  const { C, ROLE } = f;
  const label = (x, y, s, color = C.muted) => f.text(x, y, s, { cls: "mono", size: 18, color, anchor: "middle", halo: true });

  card(f, 20, 40, 200, 100, "Agent", ROLE.model, ["moves, cells"]);
  card(f, 280, 40, 200, 100, "reset", ROLE.interface, ["grades the try"]);
  card(f, 540, 40, 190, 100, "Tries left?", ROLE.interface);
  card(f, 790, 40, 190, 100, "Last try", C.muted, ["moves refused"]);
  card(f, 540, 270, 190, 110, "Sim reset", ROLE.environment, ["task args", "same seed"]);
  card(f, 280, 270, 200, 110, "Reply", ROLE.interface, ["score", "tries_left, scene"]);

  f.arrow(226, 90, 274, 90, { color: ROLE.action });
  f.arrow(486, 90, 534, 90, { color: C.muted });
  f.arrow(736, 90, 784, 90, { color: C.muted });
  label(760, 74, "no");
  f.arrow(635, 146, 635, 264, { color: C.muted });
  label(662, 212, "yes");
  f.arrow(534, 325, 486, 325, { color: ROLE.environment });
  f.arrow(274, 325, 120, 146, { color: ROLE.observation, bend: -40, dash: [7, 6] });
  label(110, 290, "next try", ROLE.observation);
  return f;
}

function triesTimeline() {
  const f = figure(1000, 470, { seed: 5 });
  const { C, ROLE } = f;
  const tries = [[190, 430], [465, 705], [740, 980]];
  const lane = (y, s) => f.text(10, y, s, { cls: "mono", size: 16, color: C.muted });

  lane(118, "tries");
  lane(228, "recording");
  lane(343, "trace");
  tries.forEach(([a, b], i) => {
    f.box(a, 85, b - a, 56, `try ${i + 1}`, ROLE.interface, { fs: 26 });
    f.box(a, 200, b - a, 48, `try ${i + 1}'s ticks`, ROLE.environment, { fs: 22 });
  });
  f.box(190, 312, 790, 54, "", ROLE.observation);

  for (const [x, score, left] of [[447, "0.0", 2], [722, "1.0", 1]]) {
    f.arrow(x, 58, x, 258, { color: C.ink, dash: [6, 6], head: false, width: 1.6 });
    f.arrow(x, 304, x, 374, { color: C.ink, dash: [6, 6], head: false, width: 1.6 });
    f.text(x, 42, `reset: ${score}, ${left} left`, { cls: "mono", size: 18, anchor: "middle", halo: true });
  }
  f.text(980, 42, "episode ends", { cls: "mono", size: 18, anchor: "end" });
  f.text(585, 288, "each try graded on its own ticks", { cls: "note", size: 21, color: C.muted, anchor: "middle" });
  f.text(585, 405, "one trace, one video per camera, cut at each reset", { cls: "note", size: 21, color: C.muted, anchor: "middle" });
  f.text(585, 450, "episode grade = try 3's score, not the best", { cls: "mono", size: 19, color: ROLE.interface, anchor: "middle" });
  return f;
}

export const figures = { "tries-loop": triesLoop, "tries-timeline": triesTimeline };
