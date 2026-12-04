rua has no preferred robot, sim or environment. Nothing in `src/rua` names a specific robot or imports a simulator.
The YAM arm and its MuJoCo sim live in `examples/yam/` only as an example. Tests use the doubles in `tests/`, never an example.
Do not present YAM, MuJoCo or any env as the default in code, docs, names or install commands.
