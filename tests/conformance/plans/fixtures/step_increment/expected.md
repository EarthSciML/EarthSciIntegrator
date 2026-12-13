# Step increment

## remap

Each sequence invocation advances mass and count with two Euler half-steps. Its map then multiplies each cell's new count by one plus the net change in that cell's mass over both half-steps. The runtimes compare the three macro steps, including the shortened final one, against this two-stage recurrence. The declared growth defaults are deliberately different from the captured values.

The plan carries the map's binding to the growth subcycle. The map document declares `Box.growth` as a shaped parameter.

## leaf

The leaf case reads the same increment as a rate coefficient for a cell-scoped Euler leaf. Its state Jacobian differentiates the count equation with the growth parameter held fixed.
