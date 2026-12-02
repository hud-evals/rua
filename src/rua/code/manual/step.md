## `robot.step`

`robot.step(targets)` plays one control step, `1 / robot.spec.control_rate` seconds, toward
`targets` and returns a `StepResult`: `.state` as in an `Observation`, `.step` the steps played,
`.t` the episode seconds and `.ended`. `targets` is one keyframe without `t`: a dict that names
parts and dimensions, in the units of `robot.spec`. Use it to run a controller that reads the
state between steps. `robot.observe()` has the cameras; a step returns no images.

```python
for _ in range(100):
    height = robot.observe().state["arm"]["pose"]["z"]
    if height <= 0.05:
        break
    robot.step({"arm": {"z": height - 0.002}})
```

- A part or dimension a step leaves out keeps its last command. A velocity part keeps its last
  velocity until a step changes it.
- A step is checked the way `robot.move` is, one tick at a time: the ranges, then the speed
  against the previous command (not the measured value, so a robot that lags does not hide a
  jump), then what the robot itself checks. A position part with an acceleration limit is also
  checked for how much its speed changes from one step to the next. The first step of an
  episode starts from the measured value.
- A step that is not allowed raises `robot.Refused` or `robot.Vetoed` with a reason that names
  the largest change one step allows, and plays nothing. The robot keeps its last command.
- When a cell ends, raises or is interrupted, every velocity part ramps down to zero as fast as
  its acceleration limit allows, and the ticks that takes are part of that cell's reply.
