## `track`

`track(frames, points, query_frame=0)` follows points through a sequence of images with a
point-tracking model and returns `Tracks`. `frames` are at least two images of one camera in time
order, each a `Camera`, an array or a PIL image, all the same size. `points` is a list of
`[x, y]` pixels in the frame `query_frame`.

`Tracks` has `.tracks`, `(frames, points, 2)` pixels `x, y`, and `.visible`, `(frames, points)`
bool. Where a point is not visible its track is the model's guess. Collect the frames yourself,
for example one `robot.observe().cameras[name]` after each `robot.move`. If the model service is
down or slow, `track` raises `robot.ServiceError`.
