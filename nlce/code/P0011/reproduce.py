"""Khatami and Rigol, J. Phys.: Conf. Ser. 402, 012018 (2012), Fig. 4. The distorted kagome lattice.

Heisenberg antiferromagnet with S = 1/2, Eq. (1), H = Σ_<ij> J_ij S_i·S_j, on the pinwheel-distorted
kagome lattice of Fig. 1 with J1 = 1 and J2 = J3 = J4 = λ = 0.7. The unit cell has 12 spins. Six
strong bonds J1, the dimers, surround a hexagon like the vanes of a pinwheel. Of the eight
triangles in a cell, six contain a dimer and the end of the next one. The other two are empty:
each joins the outer ends of three dimers from three pinwheels.

Numerical linked cluster expansion in dimers for the heat capacity, entropy and uniform
susceptibility. The paper keeps only the clusters whose dimers are connected through complete
triangles, so a cluster contains one or three of the dimers at an empty triangle but never two. The
number of clusters in Table 1 confirms this. GLC has no such expansion. It solves the finite
clusters, and the sum over clusters is done here.
"""
import csv
import json
import numpy as np
import glc

lam = 0.7
max_dimers = 8

# Dimer (x, y, k) is vane k = 0, ..., 5 of the pinwheel in cell (x, y). The pinwheels form a
# triangular lattice, and these are the steps to the six neighbours of a pinwheel in turn.
steps = [(1, 0), (0, 1), (-1, 1), (-1, 0), (0, -1), (1, -1)]

def empty_triangle(dimer):
    """The other two dimers at the empty triangle where this one ends."""
    x, y, k = dimer
    (a, b), (c, d) = steps[k], steps[(k+1) % 6]
    return [(x+a, y+b, (k+2) % 6), (x+c, y+d, (k+4) % 6)]

def neighbours(dimer):
    x, y, k = dimer
    return empty_triangle(dimer) + [(x, y, (k+1) % 6), (x, y, (k-1) % 6)]

def complete(cluster):
    """Add the third dimer of every empty triangle that has two."""
    cluster = set(cluster)
    while True:
        third = {t for dimer in cluster for t in empty_triangle(dimer)
                 if any(s in cluster for s in empty_triangle(dimer) if s != t)} - cluster
        if not third:
            return frozenset(cluster)
        cluster |= third

def shifted(cluster):
    """The translated copy whose first dimer is in cell (0, 0)."""
    a, b, _ = min(cluster)
    return frozenset((x-a, y-b, k) for x, y, k in cluster)

def shape(cluster):
    """The same for all copies of a cluster under translations and rotations by 60 degrees."""
    copies = []
    for _ in range(6):
        cluster = {(-y, x+y, (k+1) % 6) for x, y, k in cluster}
        copies.append(sorted(shifted(cluster)))
    return tuple(min(copies))

def subclusters(cluster):
    """Every cluster of the expansion that is part of this one."""
    found = {frozenset([dimer]) for dimer in cluster}
    pending = list(found)
    while pending:
        part = pending.pop()
        for dimer in {n for d in part for n in neighbours(d)} & cluster - part:
            larger = complete(part | {dimer})
            if larger not in found:
                found.add(larger)
                pending.append(larger)
    return found

# All clusters with up to eight dimers, one of each set of translated copies.
clusters = {frozenset([(0, 0, k)]) for k in range(6)}
pending = list(clusters)
while pending:
    cluster = pending.pop()
    for dimer in {n for d in cluster for n in neighbours(d)} - cluster:
        larger = shifted(complete(cluster | {dimer}))
        if len(larger) <= max_dimers and larger not in clusters:
            clusters.add(larger)
            pending.append(larger)

# Evaluate at the temperatures read from the figure.
with open("reference.csv") as f:
    T = sorted({float(row["x"]) for row in csv.DictReader(f)})

def solve(cluster):
    """Heat capacity, entropy and susceptibility of one cluster at every temperature."""
    cell = glc.unit_cell([1])
    ends = {}  # inner and outer end of each dimer
    for i, dimer in enumerate(cluster):
        ends[dimer] = [cell.add_site([(2*i + j)/(2*len(cluster))]) for j in (0, 1)]
    model = glc.model(cell, spin=0.5)
    for (x, y, k), (inner, outer) in ends.items():
        model.add_exchange(inner, outer, [0], 1)
        following = ends.get((x, y, (k+1) % 6))  # the inner end completes a triangle with this dimer
        if following:
            model.add_exchange(inner, following[0], [0], lam)
            model.add_exchange(outer, following[0], [0], lam)
        for other in empty_triangle((x, y, k)):
            if other in ends and (x, y, k) < other:
                model.add_exchange(outer, ends[other][1], [0], lam)
    # Double precision is enough here, and faster for 16 spins.
    calc = glc.nlce(model, expansion=glc.cells(), order=1, temperatures=T, arithmetic="double")
    calc.add_observable("Sz", glc.spin("z"))
    result = calc.run(threads=8)
    return np.array([result.heat_capacity(per="cell").at_order(1),
                     result.entropy(per="cell").at_order(1),
                     result.susceptibility("Sz", per="cell").at_order(1)])

# The weight of a cluster is its property minus the weights of all smaller clusters inside it, Eq. (3).
# It is the same for every cluster of one shape. Sum the weights by the number of dimers.
weight = {}
increment = np.zeros((max_dimers, 3, len(T)))
for cluster in sorted(clusters, key=len):
    name = shape(cluster)
    if name not in weight:
        weight[name] = solve(name) - sum(weight[shape(part)] for part in subclusters(cluster) - {cluster})
    increment[len(cluster) - 1] += weight[name]/12  # per spin

heat, entropy, chi = np.cumsum(increment, axis=0).transpose(1, 0, 2).tolist()
data = {"T": T, "heat_capacity": heat, "entropy": entropy, "chi_z": chi}
with open("result.json", "w") as f:
    json.dump(data, f)
