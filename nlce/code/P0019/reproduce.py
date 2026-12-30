"""Tang, Iyer and Rigol, Phys. Rev. B 91, 174413 (2015), Figs. 3 and 4, panels (a) to (c).

Ising model with S = 1/2, Eq. (1), H = Σ_<ij> J_ij Sᶻ_i Sᶻ_j, on the square and honeycomb lattices.
J_ij = 1 in the clean system. In the disordered system every J_ij is 1 or -1 with equal
probability, and the energy, entropy and heat capacity are averaged over all signs.

Numerical linked cluster expansion in connected clusters of sites. For the clean system GLC does all
of it. GLC has no average over disorder, so for the disordered system it only solves the finite
clusters, and the sum over clusters, Eqs. (5) to (7), is done here.

That sum needs only the clusters that stay connected when any one site is removed. If a cluster
consists of parts A and B that share one site s, then Z = Z_A Z_B/2 for every choice of signs, because
without a field each part has the same weight for both directions of the shared spin. Then ln Z, E, S
and Cv are the sum of those of A and B minus those of s, and the weight of the cluster is zero.
"""
import csv
import json
from itertools import permutations, product
import numpy as np
import glc

# Evaluate at the temperatures read from the figures.
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))
T = {name: sorted({float(row["x"]) for row in reference if row["model"] == name})
     for name in ("sq_ising_c", "hc_ising_c", "sq_ising_d", "hc_ising_d")}

def ising(J):
    return [[0, 0, 0], [0, 0, 0], [0, 0, J]]

# The clean system, with up to 15 sites on the square and 17 on the honeycomb lattice.
square = glc.model(glc.unit_cell([1, 0], [0, 1]))
a = square.add_spin(0.5)
for r in ([1, 0], [0, 1]):
    square.add_exchange(a, a, r, ising(1))

honeycomb = glc.model(glc.unit_cell([1, 0], [0, 1], coordinates="fractional"))
a, b = honeycomb.add_spin(0.5, [1/3, 1/3]), honeycomb.add_spin(0.5, [2/3, 2/3])
for r in ([0, 0], [-1, 0], [0, -1]):
    honeycomb.add_exchange(a, b, r, ising(1))

data = {}
for name, model, order in (("sq_ising_c", square, 15), ("hc_ising_c", honeycomb, 17)):
    # There are over 100,000 clusters. max_clusters adds a count limit to the workspace budget.
    calc = glc.nlce(model, expansion=glc.sites(), order=order, temperatures=T[name],
                    limits={"max_clusters": 40_000_000})
    result = calc.run(threads=8)
    # Values per site, summed through 1, 2, 3, ... sites.
    data[name] = {"T": T[name], "energy": result.energy.values, "entropy": result.entropy().values,
                  "heat_capacity": result.heat_capacity().values}

# The disordered system. Sites are (x, y) on the square lattice. On the honeycomb lattice they are
# (x, y, z) with x + y + z = 0 or 1, and the bonds change one coordinate by 1.
def neighbours(site):
    if len(site) == 2:
        x, y = site
        return [(x+1, y), (x-1, y), (x, y+1), (x, y-1)]
    x, y, z = site
    d = 1 if x + y + z == 0 else -1
    return [(x+d, y, z), (x, y+d, z), (x, y, z+d)]

def translated(cluster):
    """The copy whose first site is in the cell at the origin."""
    first = min(cluster)
    shift = first if len(first) == 2 else (first[0], first[1], -first[0] - first[1])
    return frozenset(tuple(s - t for s, t in zip(site, shift)) for site in cluster)

def shape(cluster):
    """The same for all copies of a cluster under the symmetries of the lattice."""
    copies = []
    if len(min(cluster)) == 2:
        for (i, j), (p, q) in product(permutations(range(2)), product((1, -1), repeat=2)):
            copies.append(translated([(p*s[i], q*s[j]) for s in cluster]))
    else:
        for i, j, k in permutations(range(3)):
            copies.append(translated([(s[i], s[j], s[k]) for s in cluster]))
            copies.append(translated([(-s[i], -s[j], 1 - s[k]) for s in cluster]))
    return min(tuple(sorted(copy)) for copy in copies)

def grow(bonds, max_sites, inside=None):
    """All clusters that no single site can split, up to translations or inside another cluster.

    Each comes from a bond by adding paths of new sites that begin and end at different sites."""
    found = set(bonds)
    pending = list(found)
    while pending:
        cluster = pending.pop()
        def new(site):
            return site not in cluster and (inside is None or site in inside)
        paths = [([t], s) for s in cluster for t in neighbours(s) if new(t) and len(cluster) < max_sites]
        while paths:
            path, start = paths.pop()
            if any(t in cluster and t != start for t in neighbours(path[-1])):
                larger = cluster.union(path)
                if inside is None:
                    larger = translated(larger)
                if larger not in found:
                    found.add(larger)
                    pending.append(larger)
            if len(cluster) + len(path) < max_sites:
                paths += [(path + [t], start) for t in neighbours(path[-1]) if new(t) and t not in path]
    return found

def average(cluster, T):
    """Average energy, entropy and heat capacity of a cluster, minus those of its single spins."""
    sites = list(cluster)
    # Turning spins over makes all bonds positive on a tree that connects the sites. The other bonds
    # close loops, and their signs are still 1 or -1 with equal probability.
    tree, reached = [], [sites[0]]
    for s in reached:
        for t in neighbours(s):
            if t in cluster and t not in reached:
                tree.append((s, t))
                reached.append(t)
    loops = [(s, t) for s in sites for t in neighbours(s)
             if t in cluster and s < t and (s, t) not in tree and (t, s) not in tree]

    # One cell holds a separate copy of the cluster for every choice of signs, so order 1 of an
    # expansion in these copies is the sum over all choices.
    choices = list(product((1, -1), repeat=len(loops)))
    model = glc.model(glc.unit_cell([1]))
    copies = []
    for n, signs in enumerate(choices):
        spin = {s: model.add_spin(0.5, [(n + i/len(sites))/len(choices)]) for i, s in enumerate(sites)}
        for (s, t), J in zip(tree + loops, (1,)*len(tree) + signs):
            model.add_exchange(spin[s], spin[t], [0], ising(J))
        copies.append(list(spin.values()))
    calc = glc.nlce(model, expansion=glc.units(copies), order=1, temperatures=T, symmetry=False)
    result = calc.run(threads=8)
    return np.array([grid.increments[1] for grid in (result.energy_per_cell, result.entropy(per="cell"),
                                                     result.heat_capacity(per="cell"))])/len(choices)

lattices = {"sq_ising_d": ([[(0, 0), (1, 0)], [(0, 0), (0, 1)]], 1, 14),
            "hc_ising_d": ([[(0, 0, 0), (1, 0, 0)], [(0, 0, 0), (0, 1, 0)], [(0, 0, 0), (0, 0, 1)]], 2, 15)}
for name, (bonds, sites_per_cell, max_sites) in lattices.items():
    # The weight of a cluster is its average minus the weights of the smaller clusters inside it, Eq. (7).
    weight = {}
    increment = np.zeros((max_sites, 3, len(T[name])))
    increment[0, 1] = np.log(2)  # the entropy of a single spin
    for cluster in sorted(grow([translated(b) for b in bonds], max_sites), key=len):
        key = shape(cluster)
        if key not in weight:
            inner = [frozenset([s, t]) for s in cluster for t in neighbours(s) if t in cluster and s < t]
            smaller = grow(inner, len(cluster), inside=cluster) - {cluster}
            weight[key] = average(cluster, T[name]) - sum(weight[shape(c)] for c in smaller)
        increment[len(cluster) - 1] += weight[key]/sites_per_cell
    energy, entropy, heat = np.cumsum(increment, axis=0).transpose(1, 0, 2).tolist()
    data[name] = {"T": T[name], "energy": energy, "entropy": entropy, "heat_capacity": heat}

with open("result.json", "w") as f:
    json.dump(data, f)
