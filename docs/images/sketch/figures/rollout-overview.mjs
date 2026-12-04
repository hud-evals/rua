// Start page: the model drives a simulator through the interface, and every run is recorded.
import { figure } from "../sketch.mjs";

function rolloutOverview() {
  const f = figure(1200, 340, { seed: 5 });
  const { C, ROLE } = f;

  f.box(40, 60, 200, 110, "LLM", ROLE.model);
  f.box(420, 60, 260, 110, "Direct control", ROLE.interface, { sub: "checked moves" });
  f.box(860, 60, 240, 110, "Simulator", ROLE.environment);
  f.box(420, 240, 260, 64, "HUD trace", C.muted, { dash: [7, 6], fs: 24 });

  f.arrow(246, 95, 414, 95, { color: ROLE.action, label: "tool calls", bend: -8 });
  f.arrow(414, 140, 246, 140, { color: ROLE.observation, label: "observations", bend: -8, dash: [7, 6], labelDy: 30 });
  f.arrow(686, 95, 854, 95, { color: ROLE.action, label: "robot wire", bend: -8 });
  f.arrow(854, 140, 686, 140, { color: ROLE.observation, label: "observations", bend: -8, dash: [7, 6], labelDy: 30 });
  f.arrow(550, 176, 550, 234, { color: C.muted, label: "records", labelDx: 52, labelDy: 4 });

  return f;
}

export const figures = { "rollout-overview": rolloutOverview };
