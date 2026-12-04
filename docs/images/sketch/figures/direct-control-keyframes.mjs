// Direct Control page: one call is a few keyframes, and the interface draws one smooth curve through them.
import { figure } from "../sketch.mjs";

function directControlKeyframes() {
  const f = figure(900, 400, { seed: 3 });
  const { ROLE } = f;

  f.box(40, 332, 820, 30, "", ROLE.environment, { r: 8 });
  f.text(60, 353, "table", { cls: "mono", size: 14, color: ROLE.environment });
  f.box(500, 276, 120, 56, "plate", ROLE.environment, { fs: 22 });

  const start = [200, 240], kf1 = [200, 80], kf2 = [560, 80], kf3 = [560, 240];
  f.curve([start, kf1, kf2, kf3], { color: ROLE.interface, width: 3 });
  const dot = ([x, y], color) => f.box(x - 9, y - 9, 18, 18, "", color, { r: 9 });
  dot(start, ROLE.robot);
  [kf1, kf2, kf3].forEach((p) => dot(p, ROLE.interface));

  const label = ([x, y], name, time, side) => {
    const anchor = side < 0 ? "end" : "start", lx = x + side * 24;
    f.text(lx, y - 2, name, { cls: "label", size: 22, anchor });
    f.text(lx, y + 20, time, { cls: "mono", size: 14, color: ROLE.interface, anchor });
  };
  label(start, "start", "t = 0 s", -1);
  label(kf1, "keyframe 1", "t = 1.5 s", -1);
  label(kf2, "keyframe 2", "t = 3.0 s", 1);
  label(kf3, "keyframe 3", "t = 4.0 s", 1);

  return f;
}

export const figures = { "direct-control-keyframes": directControlKeyframes };
