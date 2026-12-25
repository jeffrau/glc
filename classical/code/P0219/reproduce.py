"""Stanley, Phys. Rev. Lett. 20, 150 (1968), Tables I and II, for the honeycomb lattice.

Classical planar model, with unit vectors in the xy plane,
    H = -2J Σ_<ij> (Sˣ_i Sˣ_j + Sʸ_i Sʸ_j),  each bond counted once.
High-temperature series for the susceptibility and energy in j = J/kT.
"""
import json
from math import sqrt
import glc
import glc.experimental as ex

cell = glc.unit_cell([3/2, sqrt(3)/2], [3/2, -sqrt(3)/2])
cell.add_site([0, 0])
cell.add_site([1, 0])
model = glc.model(cell, spin=glc.classical_planar())
model.add_exchange(glc.neighbours(cell), -2)

# The order counts two powers of 1/T that belong to the field,
# so 11 gives the susceptibility through j⁹.
calc = ex.renormalized_high_temperature(model, order=11, arithmetic="rational")
calc.add_observable("Sx", glc.spin("x"))
result = calc.run()

data = {
    "T chi": [str(c) for c in result.susceptibility("Sx").coefficients[1:]],
    "log Z": [str(c) for c in result.log_partition().coefficients],
}
with open("result.json", "w") as f:
    json.dump(data, f)
