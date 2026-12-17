// Direct Control page: one call is a few keyframes; the hand goes from one to the next and rests at the last.
import { figure } from "../sketch.mjs";

function directControlKeyframes() {
  const f = figure(640, 300, { seed: 3 });
  const { ROLE } = f;

  f.box(30, 252, 580, 26, "", ROLE.environment, { r: 8 });
  f.text(46, 270, "table", { cls: "mono", size: 13, color: ROLE.environment });
  f.box(370, 206, 104, 46, "plate", ROLE.environment, { fs: 20 });

  const start = [170, 180], kf1 = [170, 60], kf2 = [422, 60], kf3 = [422, 180];
  [[start, kf1], [kf1, kf2], [kf2, kf3]].forEach(([[x1, y1], [x2, y2]]) =>
    f.arrow(x1, y1, x2, y2, { color: ROLE.interface, width: 2.5, head: false }));
  const dot = ([x, y], color) => f.box(x - 8, y - 8, 16, 16, "", color, { r: 8 });
  dot(start, ROLE.robot);
  [kf1, kf2, kf3].forEach((p) => dot(p, ROLE.interface));

  const label = ([x, y], name, time, side) => {
    const anchor = side < 0 ? "end" : "start", lx = x + side * 20;
    f.text(lx, y - 2, name, { cls: "label", size: 19, anchor });
    f.text(lx, y + 17, time, { cls: "mono", size: 13, color: ROLE.interface, anchor });
  };
  label(start, "start", "t = 0 s", -1);
  label(kf1, "keyframe 1", "t = 1.5 s", -1);
  label(kf2, "keyframe 2", "t = 3.0 s", 1);
  label(kf3, "keyframe 3", "t = 4.0 s", 1);

  return f;
}

export const figures = { "direct-control-keyframes": directControlKeyframes };
