"""Betts, Salevsky and Rogiers, J. Phys. A 14, 531 (1981), Eqs. (1), (5) and (7).
Triangular XY model H = −(J/2) Σ (σˣᵢσˣⱼ + σʸᵢσʸⱼ), J = 1, K = J/(k_B T).
Compute the energy through K¹² and the equal-time correlations through K⁸.
"""
import json
from math import sqrt
import glc

cell = glc.unit_cell([1, 0], [1/2, sqrt(3)/2])
a = cell.add_site([0, 0])
m = glc.model(cell, spin=0.5)
for d in ([1, 0], [0, 1], [-1, 1]):
    m.add_exchange(a, a, d, [[-2, 0, 0], [0, -2, 0], [0, 0, 0]])

# Exact traces for the energy and the two separations in Fig. 2.
thermal = glc.high_temperature(m, order=13, algorithm="abstract_graphs", arithmetic="rational")
energy = thermal.run(threads=4).energy
spins = glc.high_temperature(m, order=8, algorithm="abstract_graphs", arithmetic="rational")
spins.add_static_structure_factor({"x": glc.spin([2, 0, 0])})
r = spins.run(threads=4)

# j_ij = σˣᵢσʸⱼ − σʸᵢσˣⱼ. Both edges 3→2 and 4→1 run along [1, 0]. For two marked bonds we allow up to 100
# million clusters within the 8 GiB support budget.
bond = cell.bond(a, a, [1, 0])
j = glc.bond_operator([bond], [[0, 4, 0], [-4, 0, 0], [0, 0, 0]])
pairs = glc.high_temperature(m, order=8, symmetry={"enabled": True, "action": "spin_space"},
                             limits={"max_clusters": 100_000_000, "thermal_orbits": True,
                                     "max_support_workspace_bytes": 8*2**30,
                                     "max_local_workspace_bytes": 24*2**30})
pairs.add_static_structure_factor({"j": j})
jj = pairs.run(threads=16).correlation("j", "j", [-1, 1])

with open("result.json", "w") as f:
    json.dump({"energy": energy.coefficients_text,
               "short": list(map(str, r.correlation("x", "x", [1, 0]))),
               "long": list(map(str, r.correlation("x", "x", [-2, 1]))),
               "current": [v.real for v in jj]}, f)
