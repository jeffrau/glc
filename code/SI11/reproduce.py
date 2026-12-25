"""Lee and Wang, Physica 108B, 1067 (1981), Table I.

Easy-plane ferromagnet of spins 1 at zero temperature, Eq. (1) with a field h in the plane,
    H = D Σ_i (Sᶻ_i)² - Σ_ij J_ij S_i·S_j - h Σ_i Sˣ_i,  D > 0.
The sum over ij counts both directions, so a nearest-neighbour bond has -2J S_i·S_j. The
susceptibility to h, per spin, is expanded in the exchange about the state with every Sᶻ = 0.
The paper uses J(0) = zJ, where z is the number of neighbours, on the face-centred cubic and
triangular lattices.
"""
import json
from math import sqrt
import glc

lattices = {"fcc": (glc.unit_cell([0, 1, 1], [1, 0, 1], [1, 1, 0]), 12),
            "tr": (glc.unit_cell([1, 0], [1/2, sqrt(3)/2]), 6)}
Sz = glc.spin_components()[2]

data = {}
for lattice, (cell, z) in lattices.items():
    site = cell.add_site([0]*cell.dimension)
    model = glc.model(cell, spin=1)
    model.set_onsite(site, Sz**2)  # D = 1
    # GLC expands in the exchange, so J(0) is set to one.
    model.add_exchange(glc.neighbours(cell), -2/z)
    calc = glc.local_product(model, order=5, symmetry=True)
    calc.add_static_response(glc.spin("x"))
    data[lattice] = calc.run().static_response().susceptibility.coefficients

with open("result.json", "w") as f:
    json.dump(data, f)
