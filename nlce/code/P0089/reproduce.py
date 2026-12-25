"""Schäfer et al., Z. Naturforsch. A 81, 471 (2026), arXiv:2511.21806.

Spin-1/2 Heisenberg antiferromagnet on the maple-leaf lattice, Eq. (1),
    H = J Σ_<ij> S_i·S_j,  J = 1.
Two numerical linked cluster expansions, in hexagons and in triangles that share edges.
Table III  ground-state energy per spin, from up to three hexagons
Table IV   ground-state energy per spin, from up to twelve triangles
Fig. 12    ground-state correlations on the clusters of two and three hexagons
Fig. 5     structure factor of a single hexagon at three temperatures
"""
import json
from functools import cache
from itertools import combinations, permutations
from math import sqrt
import numpy as np
import glc

data = {}

# Table III. Six spins around a hole form a unit cell, with all bonds of unit length.
c = sqrt(3)/2
cell = glc.unit_cell([3*c, -1/2], [-c, 5/2])
hexagon = [[0, 1], [c, 1/2], [c, -1/2], [0, -1], [-c, -1/2], [-c, 1/2]]
for position in hexagon:
    cell.add_site(position)
lattice = glc.model(cell, spin=0.5)
lattice.add_exchange(glc.neighbours(cell), 1)
# An order counts hexagons. Every bond between two of them is kept.
calc = glc.nlce(lattice, expansion=glc.cells(), order=3, ground_state=True)
energy = calc.run(threads=8).energy
data["hexagons"] = [energy.at_order(n)[0] for n in (1, 2, 3)]

def open_cluster(bonds):
    """Heisenberg model on a finite set of bonds, treated as one cell without neighbours."""
    model = glc.model()
    spins = {site: model.add_spin(0.5) for site in sorted(set().union(*bonds))}
    for i, j in bonds:
        model.add_exchange(spins[i], spins[j], [0], 1)
    return model

# Fig. 12. bonds.json has the bonds of the four clusters, in the order of the authors' data
# (Zenodo 18222467). Then come all other pairs of spins.
with open("bonds.json") as f:
    clusters = json.load(f)
data["nn"], data["other"] = {}, {}
for name, bonds in clusters.items():
    model = open_cluster(bonds)
    calc = glc.nlce(model, expansion=glc.cells(), order=1, ground_state=True)
    calc.add_static_structure_factor({"Sz": glc.spin("z")})
    result = calc.run()
    spins = 1 + max(max(bond) for bond in bonds)
    others = [[i, j] for i, j in combinations(range(spins), 2) if [i, j] not in bonds]
    for group, pairs in [("nn", bonds), ("other", others)]:
        # The ground state is a singlet, so <S_i·S_j> = 3 <Sᶻ_i Sᶻ_j>.
        data[group][name] = [3*result.connected_correlation(i, j, per="cell").at_order(1)[0].real
                             for i, j in pairs]

# Fig. 5(a-c), one hexagon, Eq. (15): S(q) = 4/(3N) Σ_ij exp[iq·(r_i - r_j)] <S_i·S_j>, N = 6.
# Without a field <S_i·S_j> = 3 <Sᶻ_i Sᶻ_j>. The last temperature is the peak of the heat
# capacity, T1 = 0.479 in Fig. 2 and 10^-0.32 in the authors' data.
temperatures = [2.5, 0.8, 10**-0.32]
ring = open_cluster([[i, (i + 1) % 6] for i in range(6)])
calc = glc.nlce(ring, expansion=glc.cells(), order=1, temperatures=temperatures,
                arithmetic="double")
calc.add_static_structure_factor({"Sz": glc.spin("z")})
result = calc.run()
SzSz = np.array([[result.connected_correlation(i, j, per="cell").at_order(1)
                  for j in range(6)] for i in range(6)]).real  # sites i and j, then temperature
x, y = np.array(hexagon).T
data["maps"] = {}
for t, panel in enumerate("abc"):
    # The momenta of the authors' picture, in units of π. compare.py uses its values.
    with open(f"map-fig5{panel}.json") as f:
        spec = json.load(f)["spec"]
    qx, qy = [np.pi*np.array(spec[axis]["centres"]) for axis in "xy"]
    # exp(iq·r) on the grid, with rows for qy, columns for qx and one layer for each spin.
    wave = np.exp(1j*(qx[None, :, None]*x + qy[:, None, None]*y))
    S = 4/6 * np.einsum("abi,ij,abj->ab", wave, SzSz[:, :, t], wave.conj()).real
    data["maps"][f"fig5{panel}"] = {
        "spec": spec, "kind": "glc", "values": S.tolist(), "mask": [[""]*len(qx)]*len(qy),
        "method": "Eq. (15) with the 36 spin correlations of an isolated hexagon from GLC."}

# Table IV. The maple-leaf lattice is the triangular lattice, with sites (a, b), without the
# sites where a + 3b is a multiple of seven. Triangles share bonds, so order 0 is a single bond.
def label(site):
    return (site[0] + 3*site[1]) % 7

def neighbours(triangle):
    """The triangles that share an edge with this one."""
    for k in triangle:
        i, j = triangle - {k}
        site = (i[0] + j[0] - k[0], i[1] + j[1] - k[1])  # k reflected in the bond ij
        if label(site) != 0:
            yield frozenset([i, j, site])

def translate(cluster):
    """Move the cluster by a lattice vector so that translated copies become identical."""
    a, b = min(site for triangle in cluster for site in triangle)
    da, db = label((a, b)) - a, -b
    return frozenset(frozenset((x + da, y + db) for x, y in triangle) for triangle in cluster)

@cache
def shape(cluster):
    """A name for the cluster that does not depend on its position and orientation. Starting
    from an outer bond, read the triangle behind it and then the triangles behind its sides."""
    def read(i, j, triangles):
        for triangle in triangles:
            if i in triangle and j in triangle:
                k, = triangle - {i, j}
                rest = triangles - {triangle}
                return "(" + read(i, k, rest) + read(k, j, rest) + ")"
        return "-"
    return min(read(i, j, cluster) for triangle in cluster for i, j in permutations(triangle, 2)
               if sum({i, j} <= other for other in cluster) == 1)

@cache
def subclusters(cluster):
    """All smaller connected clusters inside, found by removing triangles from the ends."""
    found = set()
    for triangle in cluster:
        if len(cluster.intersection(neighbours(triangle))) == 1:
            rest = cluster - {triangle}
            found |= {rest} | subclusters(rest)
    return found

def ground_state_energy(bonds):
    """With an odd number of spins the ground state is degenerate, which ground_state=True
    does not allow. At this temperature only the ground states contribute."""
    calc = glc.nlce(open_cluster(bonds), expansion=glc.cells(), order=1, temperatures=1e-18,
                    arithmetic="double")
    return calc.run().energy_per_cell.at_order(1)[0]

# clusters[n] has every cluster of n triangles, one for each set of translated copies.
single = [frozenset([(a, 0), (a+1, 0), (a, 1)]) for a in range(7)]
single += [frozenset([(a+1, 0), (a, 1), (a+1, 1)]) for a in range(7)]
clusters = {1: {translate([t]) for t in single if all(label(site) != 0 for site in t)}}
for n in range(2, 13):
    clusters[n] = {translate(cluster | {t}) for cluster in clusters[n-1]
                   for triangle in cluster for t in neighbours(triangle) if t not in cluster}

# The weight of a cluster is its energy minus the weights of all bonds and clusters inside it.
bond_energy = ground_state_energy([(0, 1)])
weight = {}
orders = [15*bond_energy]  # bonds in a cell of six spins
for n in range(1, 13):
    for cluster in clusters[n]:
        if shape(cluster) not in weight:
            bonds = {frozenset(pair) for triangle in cluster for pair in combinations(triangle, 2)}
            weight[shape(cluster)] = (ground_state_energy(bonds) - len(bonds)*bond_energy
                                      - sum(weight[shape(s)] for s in subclusters(cluster)))
    orders.append(sum(weight[shape(cluster)] for cluster in clusters[n]))
data["triangles"] = [total/6 for total in orders]  # contribution of each order per spin

with open("result.json", "w") as f:
    json.dump(data, f)
