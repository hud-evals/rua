## The `move` tool beside code

This robot also has the `move` tool. It takes the keyframes `robot.move` takes, with the same
units, and plays the same checks and motion. Use it for a motion that needs no code, and code
for the rest. The two share one robot:

- A part a move leaves out holds the value the last move set, whichever of the two set it. Each
  one starts where the other stopped.
- A `move` call made while the robot is playing another call starts after that call ends.
- A refused or vetoed `move` call comes back as a reply with its reason, where `robot.move`
  raises. Either way the robot does not move.
- `robot.observe()` shows the state after any move, and `move`'s reply shows the cameras too.
