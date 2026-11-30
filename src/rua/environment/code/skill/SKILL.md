---
name: code-control
description: How to operate a robot by writing Python cells in rua's Code Control kernel: look with `show`, keep cells short, check every `robot.move` result, handle refusals with the reason, and verify the scene from fresh images before `done`.
---

# Operating a robot with Python cells

The `python` tool, `robot`, `show` and the robot spec in your prompt are the whole interface.
`MANUAL.md` in the working directory lists every call. This is how to use them well, for any robot
and any task.

## Before the first move

1. Read `print(robot.spec)` once: each part's space, frame, dimensions, ranges and units. Angles in
   `robot.move` are degrees. A `grip` part is one number, 0 open to 1 closed.
2. Look first. In the first cell call `obs = robot.observe()`, print `obs.state` (print it whole once:
   it nests a hand part's numbers, so index it only after you have seen its layout) and `show`
   every camera in `obs.cameras`. Say what each camera shows and where the hand, the objects and the goal
   are in the robot's frame. Images are the only way to learn where an object is. The state tells you
   where the robot is, never where an object is.
3. Keep your first move small: one part, a short safe distance, one axis. Print the result's gap and
   look again. It shows which way each axis points on the image and how far the robot gets against how
   far you asked.

## Writing cells

- One idea per cell while you are still learning the scene: look, or one move and its check. Several
  moves in one cell are for a path you have already verified. A long cell that keeps moving after
  something went wrong hurts more than it saves.
- Names persist. Put your helpers in the first cells (a function that moves and prints the gap, one
  that shows every camera) and reuse them. Keep numbers you measured in variables.
- Print compactly: the values you will decide on, not whole arrays. Output past a limit is cut.
- After every move, read what happened before the next one: `result.status`, the gap of each part you
  named, and fresh images. Do not assume a move reached its target. A result with a gap larger than
  the accuracy you need means it did not.
- Do arithmetic in code: compute the next target from the measured state (`obs.state`) and your own
  offsets, rather than copying numbers from earlier text.

## Planning a move

- `t` is seconds from the start of the call, above 0 and increasing. Speed is the distance between two
  keyframes divided by the time between them. Start from half of the part's speed limit. A longer
  `t` is always safe, a shorter one raises `robot.Vetoed`.
- A part you leave out keeps its last command, so a closed gripper stays closed.
- Rotations cost time. A large turn needs a long `t` even when the position barely moves.
- Move in stages you can check: above the target, down to it, act, away.

## Refusals and vetoes

- `robot.Refused` and `robot.Vetoed` move nothing. Print `error.reason`. A veto carries
  `min_duration_s`: use it with a margin of about 20 percent. A refusal names the rule you broke: a
  range, a time order, an unknown part.
- Catch them with `try`/`except robot.MoveError` so the cell goes on and prints the reason. Do not
  resend the same call. Change the one thing the reason names. Never wrap a move in a loop that retries
  without changing it.
- The gripper: after a close, read its measured value. A value near the fully closed reading means the
  fingers closed on nothing. A value that stopped short of fully closed means something is between them.
  Check it in a wrist image.

## When something did not work

- Stop and `show` fresh images before another move. Work out where the hand and the object really are
  now, then plan from there. Nothing is undone by moving back.
- Change one thing between attempts (height, angle, speed, position), so you learn which mattered.

## Before you call `done`

- The final state is what counts. `show` fresh images from every camera and check each part of the
  instruction against them, one by one. If any part is unclear or wrong, keep going.
- If everything holds, stop handling the scene: a move after success can knock it over.
- Call `done` only when the task is finished or you cannot go on, with a short reason that says what
  you checked.
