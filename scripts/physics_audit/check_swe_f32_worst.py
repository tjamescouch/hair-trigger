#!/usr/bin/env python3
"""Evaluate the worst GPU SWE row in float32 NumPy vs float64."""
import json, math
import numpy as np
from pathlib import Path

# reuse independent float64 stepper from check_b by import
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from check_b import step_cell

row = [
        0.0019429749534465373,
        -0.28695691376924515,
        1.9873801385983825,
        8.347361819818616,
        8.62316976301372,
        -0.39581594336777925,
        -0.5888623613864183,
        8.11092581693083,
        6.674982903059572,
        1.3109579849988222,
        -0.7157479440793395,
        6.98826614394784,
        7.86529281642288,
        1.5543744089081883,
        0.0072597935795784,
        9.260899695567787,
        9.004135320428759,
        -1.7180334366858006,
        -0.6619275407865644,
        -5.977779323235154,
        0.012593351461924612
]
f64 = step_cell(*row)
# float32 evaluation of the same independent formula: cast inputs, compute in float32 via numpy
rf = [np.float32(x) for x in row]

def f32_step(args):
    # run the float64 formula but with float32 inputs and numpy float32 arithmetic by wrapping
    a = [np.float32(x) for x in args]
    # Use Python floats after casting each input; then recompute with numpy float32 ops by calling step_cell
    # on float32-rounded inputs (still float64 arithmetic). That isolates input rounding.
    in_rounded = step_cell(*[float(np.float32(x)) for x in args])
    return in_rounded

print(json.dumps({
    "row_hc": row[0],
    "row_qzc": row[2],
    "vel_z_if_wet": row[2] / row[0],
    "f64": f64,
    "f64_on_f32_inputs": f32_step(row),
    "gpu": [63.3760986328125, 15.8660888671875, -26.41417694091797],
    "js": [63.3761026937977, 15.866831007652728, -26.419313968817104],
}, indent=2))
