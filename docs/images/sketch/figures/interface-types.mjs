// The three interface types from the rua blog post, one figure each. Model, controller and robot stay the same; only the pink interface changes.
import { figure } from "../sketch.mjs";

const OBS = { dash: [7, 6] };
const M = 120; // vertical centre of the row

// Same in every figure: model on the left, controller and robot in the environment.
function row(seed) {
  const f = figure(1200, 240, { seed });
  const { C, ROLE } = f;
  const m = M;
  f.frame(40, m - 78, 590, 178, "harness", C.muted);
  f.frame(730, m - 78, 430, 178, "environment", ROLE.environment);
  f.box(70, m - 42, 140, 84, "Model", ROLE.model, { sub: "LLM / VLM", fs: 22 });
  f.box(770, m - 42, 120, 84, "Controller", ROLE.controller, { sub: "System 0", fs: 20 });
  f.box(980, m - 42, 150, 84, "Robot", ROLE.robot, { sub: "set of links\nand joints", fs: 22 });
  f.arrow(896, m, 974, m, { color: ROLE.action, label: "torques", bend: -6 });
  // state + images leave the robot and curve under the controller back into the harness
  const fromRobot = (x2, y2, opts = {}) =>
    f.arrow(1050, m + 46, x2, y2, { color: ROLE.observation, label: "state + images", bend: -55, labelDy: 14, ...OBS, ...opts });
  return { f, ROLE, m, fromRobot };
}

// Hierarchical control: the model sets goals for a visuomotor policy (System 1); tools carry observations back.
function hierarchical() {
  const { f, ROLE, m, fromRobot } = row(21);
  f.box(330, m - 58, 260, 60, "VLA / WAM", ROLE.interface, { sub: "System 1", fs: 20 });
  f.box(330, m + 12, 260, 42, "tools", ROLE.interface, { fs: 18 });
  f.arrow(216, m - 26, 324, m - 26, { color: ROLE.action, label: "goals", bend: -6 });
  f.arrow(596, m - 28, 764, m - 28, { color: ROLE.action, label: "set points", bend: -10 });
  fromRobot(596, m + 33);
  f.arrow(324, m + 33, 216, m + 22, { color: ROLE.observation, label: "observations", bend: -6, labelDy: 26, ...OBS });
  return f;
}

// Code control: the model writes code; the code calls many code-based primitives (motion and perception).
function code() {
  const { f, ROLE, m, fromRobot } = row(22);
  f.box(330, m - 42, 104, 84, "code", ROLE.interface, { sub: "policy", fs: 20 });
  // code-based primitives: blank tiles under one heading stand for many
  f.text(526, m - 56, "code-based primitives", { cls: "mono", size: 13, color: ROLE.interface, anchor: "middle" });
  // 2 x 4 grid; two purple tiles are primitives that are themselves models (e.g. perception models)
  for (let i = 0; i < 8; i++) {
    const tx = 476 + (i % 2) * 54, ty = m - 42 + Math.floor(i / 2) * 22;
    f.box(tx, ty, 46, 16, "", i === 3 || i === 4 ? ROLE.model : ROLE.interface, { r: 5 });
  }
  f.arrow(216, m - 16, 324, m - 16, { color: ROLE.action, label: "writes code", bend: -6 });
  f.arrow(440, m - 22, 470, m - 32, { color: ROLE.action });
  f.arrow(582, m - 34, 764, m - 24, { color: ROLE.action, label: "set points", bend: -10, labelDx: 8 });
  fromRobot(582, m + 8, { labelDx: 14 });
  f.arrow(470, m + 8, 440, m + 22, { color: ROLE.observation, ...OBS });
  f.arrow(324, m + 22, 216, m + 22, { color: ROLE.observation, label: "observations", bend: -6, labelDy: 26, ...OBS });
  // every cell runs in the same kernel, so state carries over
  f.text(456, m + 84, "runs in a persistent kernel", { cls: "note", size: 15, color: ROLE.interface, anchor: "middle" });
  return f;
}

// Direct control: the interface is a thin layer; text actions cross it and come out as set points.
function direct() {
  const { f, ROLE, m, fromRobot } = row(23);
  f.box(452, m - 50, 18, 100, "", ROLE.interface, { r: 8 });
  f.text(461, m - 58, "interface", { cls: "mono", size: 14, color: ROLE.interface, anchor: "middle" });
  f.arrow(216, m - 16, 452, m - 16, { color: ROLE.action, label: "text actions", head: false });
  f.arrow(470, m - 16, 764, m - 16, { color: ROLE.interface, label: "set points", bend: -6 });
  fromRobot(472, m + 30, { head: false, bend: -45, labelDx: 60, labelDy: 14 });
  f.arrow(450, m + 30, 216, m + 22, { color: ROLE.observation, label: "observations + text", bend: -4, labelDy: 26, ...OBS });
  return f;
}

export const figures = {
  "interface-hierarchical": hierarchical,
  "interface-code": code,
  "interface-direct": direct,
};
