"""Abdelshafy and Rigol, Phys. Rev. E 108, 034126 (2023), Figs. 6-8 and 13.

Two numerical linked cluster expansions for spin 1/2 on the square lattice.

Figs. 6-8: Ising model with an extra coupling along one diagonal of every square, Eq. (1) with
g = 0 and Fig. 5,
    H = J Σ_<ij> Sᶻ_i Sᶻ_j + J_D Σ_<<ij>> Sᶻ_i Sᶻ_j,  J = 1.
J_D = 0 is the square lattice and J_D = 1 the triangular one. The building block is an L: a
corner at r, the spins at r + x and r + y, the two bonds and the diagonal between the ends. In
the strong embedding a cluster has every L that fits on its spins.

Fig. 13: Heisenberg model H = J Σ_<ij> S_i·S_j, built from squares that share corners.
"""
import csv
import json
import numpy as np
import glc

# Evaluate at the temperatures read from the figures.
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))
def temperatures(*models):
    return sorted({float(row["x"]) for row in reference if row["model"] in models})

data = {}

# Fig. 13. Every second square of the lattice is a unit, so that each bond belongs to one unit.
# Order n has n squares and up to 3n + 1 spins.
cell = glc.unit_cell([1, 1], [-1, 1])
a, b = cell.add_site([0, 0]), cell.add_site([1, 0])
model = glc.model(cell, spin=0.5)
model.add_exchange(glc.neighbours(cell), 1)
squares = glc.units([[a, b, a.at([1, 0]), b.at([0, 1])]])
T = temperatures("squares", "wynn")
# Double precision is enough here and below, and faster for the 16 spins of five squares.
calc = glc.nlce(model, expansion=squares, order=5, temperatures=T, arithmetic="double")
data["squares"] = {"T": T, "energy": calc.run(threads=8).energy.values}

# Figs. 6-8. There are 123001 clusters of ten L per site, but in zero field few of them matter.
# Two parts that share a single spin have log(Z/2^N) equal to the sum for the parts, and the
# same holds for the quantities that follow from it. Such a cluster adds nothing of its own.
# The file lists the 67 clusters of up to ten L that do not fall apart in this way, by the
# corners [x, y] of their L. Of two mirror images it has one. "weights" gives the total
# coefficient of each in the expansion at every order, for both mirror images and after the
# subtraction of the subclusters in Eq. (4).
#
# "around_hole" is the part of it from clusters that contain the ring of nine L around a missing
# spin. There is one such cluster per site with nine L and 15 with ten. The paper's Table II
# has just that many fewer, 31696 and 122986 in place of 31697 and 123001.
with open("clusters.json") as f:
    clusters = json.load(f)

quantities = ("energy", "heat_capacity", "entropy")
for name, J_D in {"J0": 0, "J5": 0.5, "J9": 0.9, "J10": 1}.items():
    T = temperatures(name)
    # Contributions of each order, with and without the clusters around a hole.
    total = {q: np.zeros((11, len(T))) for q in quantities}
    no_hole = {q: np.zeros((11, len(T))) for q in quantities}
    for sums in (total, no_hole):
        sums["entropy"][0] = np.log(2)  # order 0, a single spin

    for cluster in clusters:
        spins = sorted({(x + i, y + j) for x, y in cluster["corners"]
                        for i, j in [(0, 0), (1, 0), (0, 1)]})
        n = len(spins)
        isolated = glc.unit_cell([1])
        site = {r: isolated.add_site([i/n]) for i, r in enumerate(spins)}
        model = glc.model(isolated, spin=0.5)
        for x, y in cluster["corners"]:
            corner, right, up = site[x, y], site[x + 1, y], site[x, y + 1]
            for i, j, coupling in [(corner, right, 1), (corner, up, 1), (right, up, J_D)]:
                model.add_exchange(i, j, [0], [[0, 0, 0], [0, 0, 0], [0, 0, coupling]])
        # First order in cells is the open cluster by itself.
        result = glc.nlce(model, expansion=glc.cells(), order=1, temperatures=T,
                          arithmetic="double").run()
        values = {"energy": result.energy_per_cell.at_order(1),
                  "heat_capacity": result.heat_capacity(per="cell").at_order(1),
                  "entropy": np.array(result.entropy(per="cell").at_order(1)) - n*np.log(2)}
        for q in quantities:
            for order, weight in cluster["weights"].items():
                hole = cluster.get("around_hole", {}).get(order, 0)
                total[q][int(order)] += weight*np.array(values[q])
                no_hole[q][int(order)] += (weight - hole)*np.array(values[q])

    # Per site, summed through each order.
    data[name] = {"T": T, "strong": {q: total[q].cumsum(axis=0).tolist() for q in quantities},
                  "no_hole": {q: no_hole[q].cumsum(axis=0).tolist() for q in quantities}}

with open("result.json", "w") as f:
    json.dump(data, f)
