"""Herz, Schäfer, Gonzalez and Luitz, arXiv:2607.24679, Figs. 9(b), 12(a) and 12(b).

Spin-1/2 Heisenberg model on the maple-leaf lattice, Eqs. (13) and (14),
    H = Jh Σ_h S_i·S_j + Jt Σ_t S_i·S_j + Jd Σ_d S_i·S_j,
    Jh = sin θ sin φ,  Jt = sin θ cos φ,  Jd = cos θ,
with bonds along hexagons (h), triangles (t) and dimers (d). Numerical linked cluster
expansion for the heat capacity per spin. Order n has n triangles that share edges, up to 12.
Triangles share bonds, so order 0 consists of the single bonds.
"""
import csv
import json
from functools import cache
from itertools import combinations, permutations
from math import cos, sin
import numpy as np
import glc

# The maple-leaf lattice is the triangular lattice without the sites (a, b) whose label
# a + 3b (mod 7) is zero. The six sites around a hole have these labels, in order.
ring = [1, 3, 2, 6, 4, 5]

def label(site):
    return (site[0] + 3*site[1]) % 7

def bond_type(i, j):
    """The labels of a hexagon bond are neighbours on the ring, those of a dimer are opposite."""
    d = abs(ring.index(label(i)) - ring.index(label(j)))
    return {1: "h", 2: "t", 3: "d"}[min(d, 6 - d)]

def bonds(cluster):
    return {frozenset(pair) for triangle in cluster for pair in combinations(triangle, 2)}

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
                return bond_type(i, j) + "(" + read(i, k, rest) + read(k, j, rest) + ")"
        return bond_type(i, j)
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

def heat_capacity(cluster_bonds, J, temperatures):
    """Heat capacity of an open cluster at all temperatures."""
    model = glc.model()
    spins = {site: model.add_spin(0.5) for site in sorted(set().union(*cluster_bonds))}
    for i, j in cluster_bonds:
        model.add_exchange(spins[i], spins[j], [0], J[bond_type(i, j)])
    calc = glc.nlce(model, expansion=glc.cells(), order=1, temperatures=temperatures,
                    arithmetic="double")
    return np.array(calc.run().heat_capacity(per="cell").at_order(1))

# clusters[n] has every cluster of n triangles, one for each set of translated copies.
single = [frozenset([(a, 0), (a+1, 0), (a, 1)]) for a in range(7)]
single += [frozenset([(a+1, 0), (a, 1), (a+1, 1)]) for a in range(7)]
clusters = {1: {translate([t]) for t in single if all(label(site) != 0 for site in t)}}
for n in range(2, 13):
    clusters[n] = {translate(c | {t}) for c in clusters[n-1]
                   for triangle in c for t in neighbours(triangle) if t not in c}

# Evaluate at the temperatures read from the figures.
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

angles = {"f9b": (1.122, 0), "f12a": (0.2, 0.4), "f12b": (1.2, 0.2)}  # θ and φ
data = {}
for panel, (theta, phi) in angles.items():
    J = {"h": sin(theta)*sin(phi), "t": sin(theta)*cos(phi), "d": cos(theta)}
    T = sorted({float(row["x"]) for row in reference if row["model"] == panel})

    # The weight of a cluster is its heat capacity minus the weights of everything inside it.
    weight = {}
    for bond in bonds(frozenset().union(*clusters[1])):
        if bond_type(*bond) not in weight:
            weight[bond_type(*bond)] = heat_capacity([bond], J, T)
    orders = [6*weight["h"] + 6*weight["t"] + 3*weight["d"]]  # bonds in a cell of six spins
    for n in range(1, 13):
        for c in clusters[n]:
            if shape(c) not in weight:
                weight[shape(c)] = (heat_capacity(bonds(c), J, T)
                                    - sum(weight[shape(s)] for s in subclusters(c))
                                    - sum(weight[bond_type(*b)] for b in bonds(c)))
        orders.append(sum(weight[shape(c)] for c in clusters[n]))
    data[panel] = {"T": T, "C": [(total/6).tolist() for total in orders]}  # per spin

with open("result.json", "w") as f:
    json.dump(data, f)
