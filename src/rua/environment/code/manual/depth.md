## Learned depth

A camera whose robot gives no depth has its `depth` filled from a model each time you call
`robot.observe()`, and its `depth_source` is `"learned"`. `depth` is a height x width float32
array of metres along the camera's axis. It is an estimate: it can be off by several centimetres
and by more on shiny, thin or distant things, so check a value you rely on against what you can
see. A camera with sensor depth keeps it. If the model service is down or slow,
`robot.observe()` raises `robot.ServiceError`.
