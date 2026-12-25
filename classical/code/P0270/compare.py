"""Compare with Rapaport, J. Phys. C 10, L543 (1977), Tables 1 and 2, for the body-centred cubic lattice.

The tables list A_mn in
    Tχ = 1 + Σ_mn A_mn (2p-1)ᵐ wⁿ,    T³χ⁽²⁾ = -2 + Σ_mn A_mn (2p-1)ᵐ wⁿ,    w = tanh(J/T).
The paper writes χ = ∂²F/∂H². Its leading terms 1 and -2 need the opposite sign, χ = -∂²F/∂H², used here.
Here "chi2" is the coefficient of (2p-1)² in Tχ and "four2" is the one in T³χ⁽²⁾. The power is n.
Both quantities are sums over connected graphs g,
    Σ_g (number of ways per site to place g on the lattice) × L(g),
where L(g) is the average over the signs of the bonds of g, minus 1 or -2 for each site and minus L of
every smaller graph inside g.
"""
import csv
import json
from fractions import Fraction
from functools import cache
from itertools import product
import numpy as np

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

def in_w(series):
    """Substitute K = w + w³/3 + w⁵/5 + ... in a series in K = J/T."""
    out = [Fraction(0)]*len(series)
    for c in reversed(series):  # out becomes c + K·out
        out = [Fraction(c)] + [sum(out[n-k]/k for k in range(1, n+1, 2)) for n in range(1, len(series))]
    return out

def placements(bonds, neighbours, starts):
    """Number of ways to put the sites 0, 1, 2, ... of a graph on different places, with site 0 on one
    of the starts and with neighbouring places for every bond."""
    placed = [[start] for start in starts]
    for j in range(1, 1 + max(max(bond) for bond in bonds)):
        earlier = [i for i, k in bonds if k == j]  # never empty with the numbering in result.json
        placed = [places + [new] for places in placed
                  for new in set.intersection(*(neighbours(places[i]) for i in earlier)) - set(places)]
    return len(placed)

@cache
def bcc(r):
    """The eight neighbours of a site."""
    return {tuple(x + a for x, a in zip(r, step)) for step in product((-1, 1), repeat=3)}

def average(runs, quantity):
    """Average over the signs. The element [n, m] multiplies wⁿ (2p-1)ᵐ."""
    total = np.zeros((5, 5), dtype=object)
    for run in runs:
        # A bond with sign s has the probability [1 + s(2p-1)]/2.
        probability = [Fraction(1)]
        for s in run["signs"]:
            probability = np.convolve(probability, [Fraction(1, 2), Fraction(s, 2)])
        total[:, :len(probability)] += np.outer(in_w(run[quantity]), probability)
    return total

series = {}
for quantity, name, site in [("second", "chi", 1), ("fourth", "four", -2)]:
    single = np.zeros((5, 5), dtype=object)
    single[0, 0] = site  # a free spin
    total = single
    graphs = []
    for graph in result.values():  # Smaller graphs come first.
        bonds = graph["bonds"]
        sites = range(1 + max(max(bond) for bond in bonds))
        # The neighbours of each site within the graph.
        inside = {i: {j for j in sites if [i, j] in bonds or [j, i] in bonds} for i in sites}
        # Placements that differ only by a symmetry of the graph count once.
        symmetry = placements(bonds, inside.get, sites)
        L = average(graph["runs"], quantity) - len(sites)*single
        for g in graphs:
            L = L - placements(g["bonds"], inside.get, sites)//g["symmetry"] * g["L"]
        graphs.append({"bonds": bonds, "L": L, "symmetry": symmetry})
        total = total + placements(bonds, bcc, [(0, 0, 0)])//symmetry * L
    for m in range(5):
        series[f"{name}{m}"] = total[:, m]

for row in reference:
    calculated = series[row["observable"]][int(row["power"])]
    residual = calculated - Fraction(row["source"])
    row.update(actual=calculated, residual=residual,
               status="match" if abs(residual) <= Fraction(row["tolerance"]) else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
