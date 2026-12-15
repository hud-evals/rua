// Code Control page: Core mode is always on; each add-on stacks on top, and Perception calls models you run.
import { figure } from "../sketch.mjs";

function codeControlStack() {
  const f = figure(1200, 370, { seed: 7 });
  const { C, ROLE } = f;

  f.box(40, 200, 780, 130, "Core mode", ROLE.interface, { sub: "robot.move · observe · preview · spec · show\non by default" });
  f.box(40, 60, 246, 124, "Step", ROLE.controller, { sub: "robot.step\noff by default" });
  f.box(307, 60, 246, 124, "Hybrid", C.cyan, { sub: "move tool beside python\noff by default" });
  f.box(574, 60, 246, 124, "Perception", ROLE.model, { sub: "segment · track · depth\noff by default" });

  f.frame(920, 40, 250, 300, "models you run", C.muted);
  f.box(938, 64, 214, 76, "Segmentation", ROLE.model, { sub: "masks", fs: 22 });
  f.box(938, 152, 214, 76, "Tracking", ROLE.model, { sub: "point tracks", fs: 22 });
  f.box(938, 240, 214, 76, "Depth", ROLE.model, { sub: "depth maps", fs: 22 });

  f.arrow(826, 100, 914, 100, { color: ROLE.action, label: "model URL", bend: -8 });
  f.arrow(914, 150, 826, 150, { color: ROLE.observation, label: "answer", bend: -8, labelDy: 30, dash: [7, 6] });
  return f;
}

export const figures = { "code-control-stack": codeControlStack };
