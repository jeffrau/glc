"""Hamer, Oitmaa and Zheng, Phys. Rev. B 43, 10789 (1991), Tables I and II.

Spin-1/2 ferromagnetic XY model on the square lattice, Eq. (2.1),
    H = -Σ_<lm> (Sˣ_l Sˣ_m + x Sʸ_l Sʸ_m) + h Σ_i Sˣ_i,
expanded in x about the ferromagnet ordered along the x axis, at h = 0. Energy, ordered
moment, susceptibility for uniform fields along x, y and z, and energy gap of one magnon.
"""
import json
import glc

cell = glc.unit_cell([1, 0], [0, 1])
cell.add_site([0, 0])
model = glc.model(cell, spin=0.5)
model.add_exchange(glc.neighbours(cell), [[-1, 0, 0], [0, -1, 0], [0, 0, 0]])

def expansion(order):
    # The part along the axis of the spins is unperturbed. The rest is multiplied by x.
    return glc.ising(model, axes=[[1, 0, 0]], order=order, algorithm="sites", symmetry=True)

calc = glc.ising(model, axes=[[1, 0, 0]], order=14, algorithm="abstract_graphs")
calc.add_observable("Mx", glc.spin("x"))
result = calc.run(threads=6)
data = {"energy": result.energy.coefficients, "moment": result.expectation("Mx").coefficients}

# The paper goes to 14, 13 and 13.
for axis, order in [("x", 10), ("y", 11), ("z", 11)]:
    calc = expansion(order)
    calc.add_static_response(glc.spin(axis))
    data[2*axis] = calc.run(threads=8).static_response().susceptibility.coefficients

calc = expansion(10)
calc.add_excitations()
data["gap"] = calc.run(threads=8).band_series([0, 0]).coefficients  # at k = 0

with open("result.json", "w") as f:
    json.dump({"square": data}, f)
