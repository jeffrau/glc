"""Hehn, van Well and Troyer, Comput. Phys. Commun. 212, 180 (2017), arXiv:1609.01878, Table 1.

    H = Σ_<ij> J_ij S_i·S_j,  spin 1/2,
on the anisotropic triangular lattice, with J1 along two bond directions and J2 along the
third. Series in β for Tχ per spin. At each power of β it is a polynomial in J2/J1, which
the values of J2 below fix through β¹⁰. At β¹¹ and β¹² only the limits J2 = 0 (a square
lattice) and J1 = 0 (chains) are calculated.
"""
import json
from math import sqrt
import glc

# χ through βⁿ takes order n + 1, since χ enters log Z as βχh²/2. Tχ has one power less.
def T_chi(model, order, **options):
    calc = glc.high_temperature(model, order=order, symmetry=True, **options)
    calc.add_observable("Sz", glc.spin("z"))
    return calc.run(threads=8).susceptibility("Sz").coefficients[1:]

data = {"triangular": []}
cell = glc.unit_cell([1, 0], [1/2, sqrt(3)/2])
a = cell.add_site([0, 0])
for J2 in [0, 1, -1, 0.5, -0.5, 0.875, -0.875, 0.25, -0.25, 2, -2]:  # J1 = 1
    model = glc.model(cell, spin=0.5)
    model.add_exchange(a, a, [1, 0], 1)
    model.add_exchange(a, a, [0, 1], 1)
    model.add_exchange(a, a, [1, -1], J2)
    # There are over 100,000 clusters. max_clusters adds a count limit to the workspace budget. A larger
    # cache (1 GiB) lets the run reuse the traces of repeated clusters.
    data["triangular"].append([J2, T_chi(model, 12, limits={"max_clusters": 90_000_000,
                                                            "kernel_cache_bytes": 2**30})])

cell = glc.unit_cell([1])
cell.add_site([0])
model = glc.model(cell, spin=0.5)
model.add_exchange(glc.neighbours(cell), 1)
data["chain"] = T_chi(model, 24)

cell = glc.unit_cell([1, 0], [0, 1])
cell.add_site([0, 0])
model = glc.model(cell, spin=0.5)
model.add_exchange(glc.neighbours(cell), 1)
data["square"] = T_chi(model, 14, limits={"max_clusters": 14_000_000})

with open("result.json", "w") as f:
    json.dump(data, f)
