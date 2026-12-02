## `segment`

`segment(image, text=None, points=None, box=None, point_labels=None)` finds objects in an image
with a segmentation model and returns `Segments`. `image` is a `Camera` from `robot.observe()`,
an array or a PIL image. Give exactly one of:

- `text`: a short noun phrase, such as `"red cube"`. Every matching object is returned.
- `points`: a list of `[x, y]` pixels. The objects that contain them are returned.
  `point_labels` has a 1 for a point on the object and a 0 for a point off it.
- `box`: `[x0, y0, x1, y1]` in pixels. The object in that box is returned.

`Segments` has one entry per object, in the order the model ranks them: `.masks` is
`(n, height, width)` bool at the image's size, `.boxes` is `(n, 4)` pixels, `.scores` is `(n,)`,
`.labels` is a list of strings, and `len(result)` is `n`. No object found gives `n = 0`.

A score is the model's own confidence, not a probability. Check a result by eye before you rely
on it: `show(image)` with the mask drawn over it. If the model service is down or slow,
`segment` raises `robot.ServiceError`, and the robot and your names are not affected.

```python
found = segment(robot.observe().cameras["front"], "red cube")
if len(found):
    ys, xs = np.nonzero(found.masks[0])
    centre = (xs.mean(), ys.mean())
```
