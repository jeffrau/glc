"""Zheng, Singh, McKenzie and Coldea, Phys. Rev. B 71, 134422 (2005), Table I.

Spin-1/2 Heisenberg model on the spatially anisotropic triangular lattice, Eq. (1),
    H = J1 Σ_a S_i·S_j + J2 Σ_b S_i·S_j,
with J1 between neighbours along one axis and J2 between the other nearest neighbours.
High-temperature series for the uniform susceptibility per spin, through order ten in 1/T.
"""
import json
import glc

# The bonds are those of a square lattice, with J2 on its edges and J1 on one diagonal.
cell = glc.unit_cell([1, 0], [0, 1])
spin = cell.add_site([0, 0])

# At order n the series is a homogeneous polynomial of degree n in J1 and J2.
# Eleven ratios J1/J2 fix the one of degree ten. There is one more here.
couplings = [(1, 0), (0, 1), (1, 1), (1, -1), (1, 2), (1, -2),
             (2, 1), (2, -1), (1, 3), (1, -3), (3, -1), (3, 1)]  # (J2, J1)

data = []
for J2, J1 in couplings:
    model = glc.model(cell, spin=0.5)
    if J2:
        model.add_exchange(spin, spin, [1, 0], J2)
        model.add_exchange(spin, spin, [0, 1], J2)
    if J1:
        model.add_exchange(spin, spin, [1, -1], J1)
    # There are over 100,000 graphs. max_clusters adds a count limit to the workspace budget.
    calc = glc.high_temperature(model, order=10, algorithm="abstract_graphs",
                                limits={"max_clusters": 4_000_000})
    # H conserves the total Sᶻ, so T χ is its variance per spin.
    calc.add_static_structure_factor({"Sz": glc.spin("z")})
    result = calc.run(threads=8)
    data.append([J2, J1, result.variance("Sz").coefficients])

with open("result.json", "w") as f:
    json.dump(data, f)
