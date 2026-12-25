"""Butera, Cabassi, Comi and Marchesini, Comput. Phys. Commun. 44, 143 (1987), test run, p. 156.

Plane rotators (two-component unit vectors) on the triangular lattice,
    H = -Σ_<ij> S_i·S_j.
The series are in powers of β = 1/kT.
"""
import json
from math import sqrt
import glc
import glc.experimental as ex

cell = glc.unit_cell([1, 0], [1/2, sqrt(3)/2])
cell.add_site([0, 0])
model = glc.model(cell, spin=glc.classical_spin(2))
model.add_exchange(glc.neighbours(cell), -1)

# The order counts two powers of β that belong to the field,
# so 11 gives the susceptibility through β^9.
calc = ex.renormalized_high_temperature(model, order=11, arithmetic="rational")
calc.add_observable("Sx", glc.spin("x"))
thermal = calc.run()

data = {
    "log Z": [str(c) for c in thermal.log_partition().coefficients],
    "T chi": [str(c) for c in thermal.susceptibility("Sx").coefficients[1:]],
}

with open("result.json", "w") as f:
    json.dump(data, f)
