// Code Control page: Core mode is always on; Step, Perception and Hybrid stack on top, and Perception calls models you run.
import { figure } from "../sketch.mjs";

function codeControlStack() {
  const f = figure(1200, 420, { seed: 7 });
  const { C, ROLE } = f;

  f.box(40, 250, 780, 130, "Core mode", ROLE.interface, { sub: "robot.move · observe · preview · spec · show\non by default" });
  f.box(40, 110, 246, 124, "Step", C.purple, { sub: "robot.step\noff by default" });
  f.box(307, 110, 246, 124, "Perception", C.cyan, { sub: "segment · track · depth\nin development · off" });
  f.box(574, 110, 246, 124, "Hybrid", C.yellow, { sub: "move tool, no code\noff by default" });

  f.frame(920, 90, 250, 300, "models you run", C.muted);
  f.box(938, 114, 214, 76, "Segmentation", ROLE.model, { sub: "masks", fs: 22 });
  f.box(938, 202, 214, 76, "Tracking", ROLE.model, { sub: "point tracks", fs: 22 });
  f.box(938, 290, 214, 76, "Depth", ROLE.model, { sub: "depth maps", fs: 22 });

  // Perception sits in the middle, so its calls arc over Hybrid to the models
  f.arrow(430, 100, 914, 126, { color: ROLE.action, label: "model URL", bend: -125 });
  f.arrow(914, 110, 470, 100, { color: ROLE.observation, label: "answer", bend: 70, labelDy: 22, dash: [7, 6] });
  return f;
}

export const figures = { "code-control-stack": codeControlStack };
