"""Hamer and Irving, J. Phys. A 17, 1649 (1984), Tables 1 to 3.

Ising model in a transverse field on the square and triangular lattices, Eq. (2.1),
    H = Σ_i [1 - σ₃(i)] - x Σ_<ij> σ₁(i) σ₁(j) - h Σ_i σ₁(i),
with Pauli matrices σ. The field h points along the ordering axis. Expanded in x at h = 0
about the state with every σ₃ = 1. Ground-state energy, gap and susceptibility to h.
"""
import json
from math import sqrt
import glc

# Highest powers of x in Table 1. The gap on the square lattice stops at x⁶ in the paper.
lattices = {"square": ([0, 1], 7), "triangular": ([1/2, sqrt(3)/2], 6)}

data = {}
for lattice, (vector, order) in lattices.items():
    cell = glc.unit_cell([1, 0], vector)
    cell.add_site([0, 0])
    # With S = σ/2 the transverse field is 2 and the exchange is -4x. GLC expands in the
    # exchange, so x is set to one. The constant 1 per site is added in compare.py.
    model = glc.model(cell, spin=0.5, field=[0, 0, 2])
    model.add_exchange(glc.neighbours(cell), [[-4, 0, 0], [0, 0, 0], [0, 0, 0]])
    options = dict(axes=[[0, 0, 1]], order=order, algorithm="sites", symmetry=True)

    calc = glc.ising(model, arithmetic="rational", **options)
    calc.add_excitations()
    result = calc.run()
    energy = result.energy.coefficients_text
    gap = result.band_series([0, 0]).coefficients_text  # the gap is at zero momentum

    # The response to h is available in floating point only.
    calc = glc.ising(model, **options)
    calc.add_static_response(glc.spin([2, 0, 0]))  # σ₁
    chi = calc.run().static_response().susceptibility.coefficients

    data[lattice] = {"energy": energy, "gap": gap, "chi": chi}

with open("result.json", "w") as f:
    json.dump(data, f)
