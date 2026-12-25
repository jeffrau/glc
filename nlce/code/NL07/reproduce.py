"""Sherman and Singh, Phys. Rev. B 97, 014423 (2018). Kagome antiferromagnet, S = 1/2.

    H = Σ_<ij> S_i·S_j
Frequency moments of the spin structure factor in real space, Eq. (8), for k = 0 and 2,
    ρ0_ij = <Sᶻ_i Sᶻ_j>,  ρ2_ij = <Ṡᶻ_i Ṡᶻ_j>,  Ṡᶻ_i = i[H, Sᶻ_i],
from a numerical linked cluster expansion in triangles, summed through one to seven.
"""
import csv
import json
from collections import defaultdict
import numpy as np
import glc

# Evaluate at the temperatures read from the figures.
with open("reference.csv") as f:
    T = sorted({float(row["T"]) for row in csv.DictReader(f)})

cell = glc.unit_cell([2, 0], [1, 3**0.5], coordinates="fractional")
for position in ([0, 0], [1/2, 0], [0, 1/2]):
    cell.add_site(position)
bonds = glc.neighbours(cell)
model = glc.model(cell, spin=0.5)
model.add_exchange(bonds, 1)

def correlations(probe):
    """Equal-time correlations of a probe between all its positions, order by order."""
    # Double precision is much faster for 15 spins, and enough for these figures.
    calc = glc.nlce(model, expansion=glc.simplices(3, bonds=bonds), order=7, temperatures=T,
                    arithmetic="double")
    calc.add_static_structure_factor({"probe": probe})
    for n, increment in enumerate(calc.run(threads=8)["increments"]):
        for x in increment:
            if x["quantity"] == "covariance":
                yield n, x["a"], x["b"], x["delta"][:2], np.array(x["values"])[:, 0]

# Moments between site i in one unit cell and site j in the cell (dx, dy) away.
moment0 = defaultdict(lambda: np.zeros((8, len(T))))
moment2 = defaultdict(lambda: np.zeros((8, len(T))))
for n, i, j, (dx, dy), values in correlations(glc.spin("z")):
    moment0[i, j, dx, dy][n] += values

# Ṡᶻ is the net spin current into a site. The current from i to j is (S_i×S_j)ᶻ. It leaves
# the first spin of a bond and enters the second.
ends = [((bond.a.index, (0, 0), -1), (bond.b.index, bond.shift, 1)) for bond in bonds]
current = glc.bond_operator(bonds, [[0, 1, 0], [-1, 0, 0], [0, 0, 0]])
for n, a, b, (dx, dy), values in correlations(current):
    for i, u, leaves in ends[a]:
        for j, v, enters in ends[b]:
            moment2[i, j, dx + v[0] - u[0], dy + v[1] - u[1]][n] += leaves*enters*values

# Per lattice site, so that a sum over all pairs is a sum over neighbours of an average site.
data = {"T": T, "pairs": list(moment0),
        "moment0": [(moment0[pair].cumsum(axis=0)/3).tolist() for pair in moment0],
        "moment2": [(moment2[pair].cumsum(axis=0)/3).tolist() for pair in moment0]}
with open("result.json", "w") as f:
    json.dump(data, f)
