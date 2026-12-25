"""Wiedmann, Lenke, Mühlhauser and Schmidt, Phys. Rev. Research 6, 013191 (2024), Fig. 2.

Quantum Newman-Moore model, a spin 1/2 on each site of the triangular lattice, Eq. (1),
    H = -J Σ_▽ σᶻ_i σᶻ_j σᶻ_k - Γ Σ_i σˣ_i,  Γ = 1.
Numerical linked cluster expansion in downward triangles ▽ for the ground-state energy per site
e(J) of the high-field phase, and for its slope e'(J), at the self-dual point J = 1. The paper's
order 2n holds all connected clusters of up to n triangles.

GLC has no coupling of three spins. The script therefore finds the clusters and subtracts their
subclusters itself. GLC diagonalizes H on each cluster.
"""
import json
from collections import defaultdict
from itertools import combinations, permutations, product
import numpy as np
import glc

J = 1
corners = [(0, 0), (1, 0), (0, 1)]  # the three sites of the triangle at the origin
# Two triangles are linked when they share a site.
links = {(a - c, b - d) for a, b in corners for c, d in corners} - {(0, 0)}

def translate(cluster):
    """Shift a cluster so that its first triangle is at the origin."""
    a, b = min(cluster)
    return frozenset((x - a, y - b) for x, y in cluster)

def incidence(cluster):
    """For each site of the cluster, the set of triangles that meet there, as bits.

    This fixes the energy. The triangles are numbered so that clusters with the same incidence
    get the same answer, and GLC solves them once.
    """
    sites = defaultdict(list)
    for i, (x, y) in enumerate(cluster):
        for a, b in corners:
            sites[x + a, y + b].append(i)
    # Rank the triangles by their surroundings, then try every order among equal ranks.
    rank = [0]*len(cluster)
    for _ in range(3):
        around = [(rank[i], sorted(sorted(rank[j] for j in s) for s in sites.values() if i in s))
                  for i in range(len(cluster))]
        rank = [sorted(around).index(a) for a in around]
    equal = [[i for i, r in enumerate(rank) if r == value] for value in sorted(set(rank))]
    labels = []
    for order in product(*map(permutations, equal)):
        bit = {i: 1 << n for n, i in enumerate(sum(order, ()))}
        labels.append(tuple(sorted(sum(bit[i] for i in s) for s in sites.values())))
    return min(labels)

def solve(n, sites):
    """Ground-state energy of n triangles and its slope in J, less the energy -Γ of each site.

    At J = 0 all spins point along x. Each triangle flips its three spins. The state y, read as
    bits, tells which triangles have acted. A site is flipped, at a cost of 2Γ, when an odd
    number of its triangles have acted. The ground state lies among these 2^n states.
    """
    y = np.arange(2**n)
    field = np.diag([2.*sum((site & state).bit_count() % 2 for site in sites)
                     for state in y.tolist()])
    triangles = np.zeros((2**n, 2**n))
    for i in range(n):
        triangles[y, y ^ (1 << i)] = -1
    model = glc.model()
    cluster = model.add_local(field + J*triangles, {"slope": triangles})
    # Dense diagonalization. The default solver does not converge for one cluster of nine triangles.
    calc = glc.nlce(model, expansion=glc.cells(), order=1, ground_state=True, solver="ed")
    calc.add_expectation("slope", glc.operator(cluster, "slope"))
    result = calc.run()
    return np.array([result.energy_per_cell.at_order(1)[0],
                     result.expectation("slope", per="cell").at_order(1)[0].real])

# There is one triangle per site, so the sum over clusters up to translation is per site.
total = np.array([-1., 0.])  # energy and slope of a single site in the field
data = {"energy": [], "slope": []}
weight = {}
clusters = {frozenset([(0, 0)])}
for n in range(1, 10):
    same = defaultdict(list)
    for cluster in clusters:
        same[incidence(cluster)].append(cluster)
    for sites, group in same.items():
        # The weight is the cluster's value less the weights of all smaller connected clusters.
        w = solve(n, sites)
        for k in range(1, n):
            for part in combinations(group[0], k):
                w = w - weight.get(translate(part), 0)
        for cluster in group:
            weight[cluster] = w
        total = total + len(group)*w
    data["energy"].append(total[0])
    data["slope"].append(total[1])
    clusters = {translate(cluster | {(x + a, y + b)}) for cluster in clusters
                for x, y in cluster for a, b in links if (x + a, y + b) not in cluster}

with open("result.json", "w") as f:
    json.dump(data, f)
