# Controlling the robot with code

You work in a Python kernel that lives for this episode. A name you set in one cell is there in
the next, and so are imports and files in the working directory. Everything is lost when the
episode ends.

The `python` tool and the shell reach the same kernel. In the shell, `rua cell -c CODE`,
`rua cell file.py` or `echo CODE | rua cell` runs a cell and prints its reply, with a line
`image <path>` for each image it showed. It exits 1 when the cell raised.

A cell's reply has, in this order: what it printed, its error if it raised, the value of its
last expression, then a JSON body with the robot's state after the cell and the seconds and
steps the cell played. Images follow only if the cell called `show(image)`.

## `robot`

- `robot.spec` is the robot's parts with ranges, units and frames. `print(robot.spec)` shows
  the text; `robot.spec.parts` has the same as data, and `robot.spec.control_rate` is the rate.
- `robot.observe()` returns an `Observation` and plays nothing. `.state` maps each part to its
  dimensions and values, in the units of `robot.move`. `.cameras` maps a camera name to a
  `Camera` whose `.rgb` is a height x width x 3 uint8 array. `.t` is the episode seconds and
  `.step` the steps played. A `Camera` has more fields (`depth`, `K`, `pose`, `frame`) that are `None`
  until the robot gives them. See "Cameras" below.
- `robot.move(keyframes)` takes a list of keyframes with a time `t`
  in seconds from the start of the call and the parts to move, in the units of `robot.spec`
  (angles in degrees). It returns when the motion has ended, with a `MoveResult`: `.status`,
  `.elapsed_s`, `.steps` and `.parts`, each part's measured state and, for the parts the move
  named, its `gap` to the target. `result.arm` is `result.parts["arm"]`.

A move that is not valid, or asks for something the robot cannot do, raises and the robot does
not move. `robot.Refused` means the call is outside what the spec allows. `robot.Vetoed` means
the motion is too fast or not possible, and `.min_duration_s` is the least time it needs. Both
carry the reason text as `.reason`. `robot.EpisodeOver` means the episode has ended. All are
subclasses of `robot.MoveError`.

```python
try:
    result = robot.move([{"t": 1.0, "arm": {"z": 0.3}}])
except robot.Vetoed as veto:
    result = robot.move([{"t": veto.min_duration_s * 1.2, "arm": {"z": 0.3}}])
```

A script gets the same robot with `import rua; robot = rua.connect()`. The robot plays one call
at a time, in the order they come. A call whose cell is interrupted, or whose script exits, stops
its move.

## `show`

`show(image, caption=None)` saves the image as `images/NNN.png` in the working directory, puts
it in the reply under a caption that names the path, and returns the path. It takes a height x
width x 3 uint8 array, a grey height x width array, a PIL image or a `Camera`. A cell shows at
most a few images; the rest are saved and named in the reply. `show(Image.open(path))`, with
`from PIL import Image`, shows a saved image again.

Output past a limit is cut in the middle and the full text is saved in `outputs/`; the reply
says where.
