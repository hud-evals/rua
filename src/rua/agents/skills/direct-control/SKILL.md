---
name: direct-control
description: How to operate a robot through rua's Direct Control `move` tool: read the spec, calibrate with one small move, plan keyframes the robot can play, read each reply's gap and frames, recover from a refusal or veto, and check the result before calling done.
---

# Operating a robot with `move`

The tool and the robot spec in your prompt are the whole interface. This is how to use them well. It
holds for any robot and any task.

## Before the first move

1. Read the parts line by line: each part's space, frame, dimensions, ranges and units. Angles in a call
   are degrees. A `grip` part is one number, 0 open to 1 closed.
2. Look at the first frames before you plan. Say to yourself what each camera shows and where the
   hand, the objects and the goal are, in the robot's frame. Frames are the only way to learn where an
   object is. The measured state tells you where the robot is, never where an object is.
3. Make the first call small and informative: move one part a short, safe distance along one axis and
   read the reply. It confirms which way each axis points on the image and how far the robot got
   against how far you asked, before you commit to a long plan.

## Planning a call

- `t` is seconds from the start of the call, above 0 and increasing. You set the speed through `t`:
  speed is the distance between two keyframes divided by the time between them. Start from half of
  the part's speed limit. A longer `t` is always safe, a shorter one is vetoed.
- Several keyframes in one call give a path. Use them for approach, descend and retreat when you are
  sure of the geometry. Use one keyframe when you are not.
- A part you leave out keeps its last command, so a closed gripper stays closed. To hold a part
  while others move, leave it out. To pause, repeat a value at a later `t`.
- Rotations cost time. A large turn needs a long `t` and can be vetoed even when the position barely
  moves. Turn only as much as the task needs.
- Move in stages that you can check: above the target, then down to it, then act, then away. Do not
  go to the target in one move from far away.

## Reading a reply

- Every reply has each part's measured state and, for the parts you named, the gap to the target. A
  call can end short of its target. A gap larger than the accuracy you need means the move did not do
  what you asked: look at the frames and say why (contact, a limit, too little time) before moving on.
- The frames end with the moment now. Compare them with what you expected. If the picture and your
  plan disagree, believe the picture.
- The gripper: after a close, read its measured value. A value near the fully closed reading means
  the fingers closed on nothing. A value that stopped short of fully closed means something is between
  them. Check that in the wrist frame too.

## Refused and vetoed calls

- A refused or vetoed call moves nothing, and its reply says why. Read the reason. A veto names the
  least time that works: use it, with a margin of about 20 percent. A refusal names the rule you
  broke: a range, a time order, an unknown part.
- Do not resend the same call. Change the one thing the reason names.

## When a move did not work

- Stop and look again at fresh frames before another move. Work out where the hand and the object
  really are now, then plan from there. Moves are final: nothing is undone by moving back.
- Change one thing at a time between attempts: the approach height, the angle, the speed, the
  position, so you learn which one mattered.

## Before you call `done`

- The final state is what counts. Look at fresh frames from every camera and check each part of the
  instruction against them, one by one. If any part is unclear or wrong, keep going.
- If everything holds, stop handling the scene: a move after success can knock it over.
- Call `done` only when the task is finished or you cannot go on. A short reason says what you
  checked.
