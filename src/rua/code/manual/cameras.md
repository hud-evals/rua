## Cameras: pixels to world points

`robot.observe().cameras[name]` is a `Camera`. `.rgb` is always there. The other fields are `None`
for a robot whose environment does not give them, so test for `None` before you use one.

- `.K` is the 3 x 3 intrinsics in pixels: `u = fx * x / z + cx`, `v = fy * y / z + cy`, with
  `u` along the columns and `v` down the rows, row 0 at the top.
- `.pose` is the 4 x 4 matrix from the camera's frame to the world frame, and `.frame` names that
  world frame (it is the frame of the `robot.spec` parts, such as `base`). The camera's frame
  has x to the right in the image, y down and z forward. A camera on the robot has a new `.pose`
  in every observation, so read it from the observation you use the image of.
- `.depth` is a height x width float32 array of the distance along the camera's z axis, in
  metres, `NaN` where the sensor saw no surface. `.depth_source` is `"sensor"`.

A pixel `(u, v)` with depth `z` is the world point:

```python
cam = robot.observe().cameras["front"]
u, v = 120, 140
z = cam.depth[v, u]
ray = np.linalg.inv(cam.K) @ [u, v, 1.0]
world = cam.pose @ np.append(ray * z, 1.0)  # x, y, z, 1 in cam.frame
```

A world point `p` goes the other way: `q = cam.K @ (np.linalg.inv(cam.pose) @ [*p, 1])[:3]`,
then `u, v = q[0] / q[2], q[1] / q[2]`. The point is in front of the camera when `q[2] > 0`.
Depth is of the nearest surface, so it reads the face of an object toward the camera, not its
centre.
