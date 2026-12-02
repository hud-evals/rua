## `robot.preview`

`robot.preview(keyframes)` takes what `robot.move` takes and checks it the way `robot.move`
would, from the robot's state now. It plays nothing, so the robot, the episode and the held
values stay as they are. It returns a `Preview`:

- `.ok` is true when `robot.move` with the same keyframes would not raise.
- `.reason` is the text `robot.move` would raise with when `ok` is false, and `None` otherwise.
- `.min_duration_s` is the least time the whole motion needs when it is vetoed as too fast, and
  `None` otherwise.
- `.steps` and `.duration_s` are the planned setpoints: ticks and seconds. A real move can run
  a little longer, because it holds at the end until the robot settles.
- `.end` is the planned end value of each part, `{part: {dimension: value}}`, in the units of
  `robot.spec`.
- `.path` is the planned setpoint of every tick, a ticks x columns array, and `.columns` names
  the columns (`"arm.x"`). Angles are in degrees.

A refusal or a veto is not raised: read `.ok` and `.reason`. A preview does not move the robot,
so every preview starts from where the robot is now, not from the end of the last preview.

```python
frames = [{"t": 0.3, "arm": {"z": 0.3}}]
plan = robot.preview(frames)
if not plan.ok and plan.min_duration_s:
    frames[0]["t"] = plan.min_duration_s * 1.2
    plan = robot.preview(frames)
if plan.ok:
    robot.move(frames)
```
