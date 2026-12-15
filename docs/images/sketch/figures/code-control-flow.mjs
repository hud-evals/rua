// Code Control page: a cell goes from the agent to the kernel, its moves pass the checked move, and the reply comes back.
// The strokes are static rua-sketch. Small tokens, drawn with the same box primitive, travel along the arrows in a loop.
import { figure } from "../sketch.mjs";

const LOOP_S = 9;
const SAMPLES = 16;

function codeControlFlow() {
  const f = figure(1240, 380, { seed: 13 });
  const { ROLE } = f;
  const OBS = { dash: [7, 6] };

  f.box(30, 110, 180, 150, "Agent", ROLE.model, { sub: "LLM" });
  f.box(350, 110, 230, 150, "Kernel", ROLE.interface, { sub: "persistent namespace" });
  f.box(720, 110, 230, 150, "Checked move", ROLE.interface, { sub: "as in Direct Control" });
  f.frame(1070, 70, 150, 230, "environment", ROLE.environment);
  f.box(1085, 110, 120, 150, "Robot", ROLE.robot);

  // Commands go right along the top lane; replies come back along the bottom lane.
  const lanes = {
    cell: [216, 150, 344, 150, -8],
    move: [586, 150, 714, 150, -8],
    setpoints: [956, 150, 1079, 150, -8],
    result: [714, 220, 586, 220, -8],
    reply: [344, 220, 216, 220, -8],
    observe: [1100, 266, 586, 246, -70],
  };
  const draw = (name, label, opts) => {
    const [x1, y1, x2, y2, bend] = lanes[name];
    f.arrow(x1, y1, x2, y2, { bend, label, ...opts });
  };
  // Labels sit clear of the tokens that fly along each arrow.
  draw("cell", "python(code)", { color: ROLE.action, labelDy: -26 });
  draw("move", "robot.move", { color: ROLE.action, labelDy: -26 });
  draw("setpoints", "setpoints", { color: ROLE.action, labelDy: -26 });
  draw("result", "result", { color: ROLE.observation, labelDy: -28, ...OBS });
  draw("reply", "reply", { color: ROLE.observation, labelDy: -28, ...OBS });
  // State and images come from the robot itself, not through the checked move.
  draw("observe", "robot.observe()", { color: ROLE.observation, labelDy: 36, ...OBS });
  f.text(842, 346, "state + images", { cls: "mono", size: 14, color: ROLE.observation, anchor: "middle", halo: true });

  // One cell: look, move, get the result, reply. Each token flies from `from` to `to` seconds of the loop.
  const tokens = [
    { name: "cell", lane: "cell", from: 0.3, to: 1.2, color: ROLE.action },
    { name: "state", lane: "observe", from: 1.7, to: 3.0, color: ROLE.observation, dash: OBS.dash },
    { name: "move", lane: "move", from: 3.4, to: 4.1, color: ROLE.action },
    { name: "move", lane: "setpoints", from: 4.5, to: 5.2, color: ROLE.action },
    { name: "result", lane: "result", from: 5.6, to: 6.3, color: ROLE.observation, dash: OBS.dash },
    { name: "reply", lane: "reply", from: 6.7, to: 7.6, color: ROLE.observation, dash: OBS.dash },
  ];

  const baseSVG = f.toSVG;
  f.toSVG = (options) => baseSVG(options).replace("</svg>", `${animate(tokens, lanes)}</svg>`);
  return f;
}

// A token is a small rua-sketch box centred on the origin, moved along its arrow by a CSS keyframe animation.
function animate(tokens, lanes) {
  const keyframes = [];
  const groups = tokens.map((token, index) => {
    const art = figure(100, 50, { seed: 31 + index });
    art.box(-36, -15, 72, 30, token.name, token.color, { fs: 16, r: 8, dash: token.dash });
    const items = art.toSVG().split("</defs>")[1].replace(/<\/svg>\s*$/, "");

    const [x1, y1, x2, y2, bend] = lanes[token.lane];
    const length = Math.hypot(x2 - x1, y2 - y1);
    const cx = (x1 + x2) / 2 - ((y2 - y1) / length) * bend;
    const cy = (y1 + y2) / 2 + ((x2 - x1) / length) * bend;
    const percent = (seconds) => ((seconds / LOOP_S) * 100).toFixed(2);
    const steps = Array.from({ length: SAMPLES + 1 }, (_, k) => {
      const u = k / SAMPLES;
      const x = (1 - u) ** 2 * x1 + 2 * (1 - u) * u * cx + u ** 2 * x2;
      const y = (1 - u) ** 2 * y1 + 2 * (1 - u) * u * cy + u ** 2 * y2;
      const fade = Math.min(1, u * 8, (1 - u) * 8);
      return `${percent(token.from + u * (token.to - token.from))}% { transform: translate(${x.toFixed(1)}px, ${y.toFixed(1)}px); opacity: ${fade.toFixed(2)} }`;
    });
    keyframes.push(`@keyframes token-${index} { 0%, 100% { opacity: 0 } ${steps.join(" ")} }`);
    return `<g class="token" style="animation-name: token-${index}">${items}</g>`;
  });
  return `<style>
.token { opacity: 0; animation: ${LOOP_S}s linear infinite; }
${keyframes.join("\n")}
@media (prefers-reduced-motion: reduce) { .token { animation: none; } }
</style>
${groups.join("\n")}
`;
}

export const figures = { "code-control-flow": codeControlFlow };
