// Concepts page: which process each part of a rollout lives in.
import { figure } from "../sketch.mjs";

function rolloutParts() {
  const f = figure(1360, 520, { seed: 9 });
  const { C, ROLE } = f;

  f.frame(30, 330, 230, 150, "agent", C.muted);
  f.box(50, 355, 190, 100, "LLM", ROLE.model);

  f.frame(340, 70, 380, 410, "HUD environment", C.muted);
  f.box(370, 105, 320, 84, "Task template", ROLE.environment, { sub: "sim.reset / sim.result" });
  f.box(370, 235, 320, 70, "RobotEndpoint", ROLE.environment);
  f.box(370, 355, 320, 100, "DirectControl", ROLE.interface, { sub: "checked moves" });
  f.arrow(530, 193, 530, 231, { color: C.muted });
  f.arrow(530, 309, 530, 351, { color: C.muted, head: false });

  f.frame(880, 190, 450, 170, "sim process", ROLE.environment);
  f.box(905, 235, 180, 70, "RobotBridge", ROLE.environment, { fs: 22 });
  f.box(1130, 235, 180, 70, "Your sim", ROLE.environment, { fs: 22 });
  f.arrow(1091, 270, 1124, 270, { color: ROLE.action });

  f.arrow(246, 385, 364, 385, { color: ROLE.action, label: "mcp", bend: -6 });
  f.arrow(364, 430, 246, 430, { color: ROLE.observation, label: "observations", bend: -6, dash: [7, 6], labelDy: 30 });
  f.arrow(696, 270, 898, 270, { color: ROLE.action, label: "control channel", bend: -6 });
  f.arrow(696, 385, 930, 311, { color: ROLE.action, label: "robot wire", bend: -14, labelDx: -10 });
  f.arrow(1000, 311, 696, 430, { color: ROLE.observation, label: "observations", bend: -40, dash: [7, 6], labelDy: 30 });

  return f;
}

export const figures = { "rollout-parts": rolloutParts };
