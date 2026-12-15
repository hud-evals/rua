// Code Control page: Core mode is always on; each add-on stacks on top, and Perception calls models you run.
import { figure } from "../sketch.mjs";

function codeControlStack() {
  const f = figure(1200, 370, { seed: 7 });
  const { C, ROLE } = f;

  f.box(40, 200, 720, 130, "Core mode", ROLE.interface, { sub: "robot.move · observe · preview · spec · show\non by default" });
  f.box(40, 60, 346, 124, "Step add-on", ROLE.controller, { sub: "robot.step\noff by default" });
  f.box(414, 60, 346, 124, "Perception add-on", ROLE.model, { sub: "segment · track · learned depth\noff by default" });

  f.frame(900, 40, 270, 300, "models you run", C.muted);
  f.box(920, 64, 230, 76, "Segmentation", ROLE.model, { sub: "masks", fs: 22 });
  f.box(920, 152, 230, 76, "Tracking", ROLE.model, { sub: "point tracks", fs: 22 });
  f.box(920, 240, 230, 76, "Depth", ROLE.model, { sub: "depth maps", fs: 22 });

  f.arrow(766, 100, 894, 100, { color: ROLE.action, label: "model URL", bend: -8 });
  f.arrow(894, 150, 766, 150, { color: ROLE.observation, label: "answer", bend: -8, labelDy: 30, dash: [7, 6] });
  return f;
}

export const figures = { "code-control-stack": codeControlStack };
