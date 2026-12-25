"""Ixert, Tischler and Schmidt, Phys. Rev. B 92, 174422 (2015), Figs. 6-9.

Spin-1 Heisenberg antiferromagnet on the trimerized kagome lattice, Eq. (1),
    H = J Σ_△ S_i·S_j + λJ Σ_▽ S_i·S_j,  J = 1.
The first sum runs over the bonds of up-triangles and the second over those of down-triangles.
Numerical linked cluster expansion for the ground-state energy, in clusters of whole up-triangles
with all λ bonds between them. This script finds
  - the sum over all clusters of up to three triangles of the kagome lattice, and
  - the energy of single clusters, for the chains and the reorganized expansion of the paper.
"""
import csv
import json
from itertools import combinations
import glc

# λ bonds as (corner, corner, step from the up-triangle of the first to that of the second).
weak = [(1, 0, (1, 0)), (1, 2, (1, -1)), (2, 0, (0, 1))]

# Clusters, by the positions of their up-triangles.
clusters = {
    "chain 1": [(0, 0)],
    "chain 2": [(0, 0), (1, 0)],
    "chain 3": [(0, 0), (1, 0), (2, 0)],
    "chain 4": [(0, 0), (1, 0), (2, 0), (3, 0)],  # Fig. 4
    "rhombus": [(0, 0), (1, 0), (0, 1), (1, -1)],  # "Triangle 2" of Fig. 3
}

def ground_state(model, order, **solver):
    calc = glc.nlce(model, expansion=glc.cells(), order=order, ground_state=True, **solver)
    return calc.run(threads=8).energy_per_cell.at_order(order)[0]

# Up to nine spins, find all levels. Double precision is ten times faster and good to 1e-12.
all_levels = dict(solver="ed", arithmetic="double")
# Beyond that, find the lowest states by iteration, which is slow to converge for small λ.
# The default limit of 500 iterations is too low for some λ below 0.1.
lowest_level = dict(solver="auto", limits={"nlce_max_iterations": 2000})

def kagome(lam):
    """Energy per up-triangle, with all clusters of up to three of them."""
    cell = glc.unit_cell([1, 0], [1/2, 3**0.5/2], coordinates="fractional")
    corners = [cell.add_site(r) for r in ([0, 0], [1/2, 0], [0, 1/2])]
    model = glc.model(cell, spin=1)
    for i, j in combinations(corners, 2):
        model.add_exchange(i, j, [0, 0], 1)
    for i, j, step in weak:
        model.add_exchange(corners[i], corners[j], step, lam)
    return ground_state(model, 3, **all_levels)

def cluster(triangles, lam):
    """Energy of a single cluster.

    When λ bonds reach only one corner of a triangle, the other two spins enter through their
    sum S, which is conserved. In the ground state S = 1, as in the singlet of one triangle. One
    spin 1 then takes the place of both, and the bond between them adds [S(S+1) - 4]/2 = -1.
    """
    bonds = [((x, y, i), (x + dx, y + dy, j)) for x, y in triangles for i, j, (dx, dy) in weak
             if (x + dx, y + dy) in triangles]
    joined = {spin for bond in bonds for spin in bond}
    spins, strong, constant = [], [], 0
    for x, y in triangles:
        corners = [(x, y, i) for i in range(3)]
        free = [spin for spin in corners if spin not in joined]
        if len(free) >= 2:
            corners.remove(free[0])
            constant -= 1
        spins += corners
        strong += combinations(corners, 2)

    def energy(spins, **solver):
        model = glc.model(glc.unit_cell([1]))  # The cluster is one cell, with no bonds between cells.
        site = {spin: model.add_spin(1, [n/len(spins)]) for n, spin in enumerate(spins)}
        for i, j in strong:
            model.add_exchange(site[i], site[j], [0], 1)
        for i, j in bonds:
            model.add_exchange(site[i], site[j], [0], lam)
        return ground_state(model, 1, **solver) + constant

    if len(triangles) < 4:
        return energy(spins, **all_levels)
    # The iteration gets stuck at a few λ, which can differ between machines. With the spins in
    # another order it starts from another vector. The energy stays the same.
    for n in range(len(spins)):
        try:
            return energy(spins[n:] + spins[:n], **lowest_level)
        except RuntimeError as error:
            stuck = error
    raise stuck

# Calculate at the values of λ read from the figures. Only some curves need four triangles.
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

data = {}
for lam in dict.fromkeys(row["exchange"] for row in reference):
    rows = [row for row in reference if row["exchange"] == lam]
    needed = ["chain 1", "chain 2", "chain 3"]
    if any(row["power"] == "4" for row in rows):
        needed.append("chain 4")
    if any(row["observable"] == "reorg2" for row in rows):
        needed.append("rhombus")
    data[lam] = {name: cluster(clusters[name], float(lam)) for name in needed}
    data[lam]["kagome"] = kagome(float(lam))

with open("result.json", "w") as f:
    json.dump(data, f)
