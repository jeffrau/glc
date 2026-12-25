"""Compare with Domb, J. Phys. A 9, L17 (1976), Eq. (6), for the face-centred cubic lattice.

Averaged over the signs of the bonds,
    [ln Z]/N = ln 2 + 6 ln cosh K - 4w⁶ - (33/2)w⁸ - 12w¹⁰ + 291w¹² + ...,  w = tanh K,  K = J/kT.
The powers of w are a sum over star graphs g,
    Σ_g (number of ways per site to place g on the lattice) × L(g),
where L(g) is the average of ln Z - (sites)·ln 2 - (bonds)·ln cosh K for g, minus L of every smaller star
graph inside g.
"""
import csv
import json
from fractions import Fraction
from functools import cache

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

def in_w(series):
    """Substitute K = w + w³/3 + w⁵/5 + ... in a series in K."""
    out = [Fraction(0)]*len(series)
    for c in reversed(series):  # out becomes c + K·out
        out = [Fraction(c)] + [sum(out[n-k]/k for k in range(1, n+1, 2)) for n in range(1, len(series))]
    return out

# ln cosh K = w²/2 + w⁴/4 + w⁶/6 + ...
log_cosh = [Fraction(1, n) if n and n % 2 == 0 else 0 for n in range(13)]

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
def fcc(r):
    """The twelve neighbours of a site."""
    x, y, z = r
    return {(x+a, y+b, z+c) for a in (-1, 0, 1) for b in (-1, 0, 1) for c in (-1, 0, 1)
            if abs(a) + abs(b) + abs(c) == 2}

graphs = []
total = [0]*13
for run in sorted(result.values(), key=lambda run: len(run["bonds"])):  # smaller graphs first
    bonds = run["bonds"]
    sites = range(1 + max(max(bond) for bond in bonds))
    # The neighbours of each site within the graph.
    inside = {i: {j for j in sites if [i, j] in bonds or [j, i] in bonds} for i in sites}
    # Placements that differ only by a symmetry of the graph count once.
    symmetry = placements(bonds, inside.get, sites)
    # GLC leaves out ln 2. All choices of the signs are equally likely.
    log_Z = [in_w(series) for series in run["log Z"]]
    average = [sum(terms)/len(log_Z) for terms in zip(*log_Z)]
    L = [a - len(bonds)*c for a, c in zip(average, log_cosh)]
    for g in graphs:
        number = placements(g["bonds"], inside.get, sites) // g["symmetry"]
        L = [a - number*b for a, b in zip(L, g["L"])]
    graphs.append({"bonds": bonds, "L": L, "symmetry": symmetry})
    number = placements(bonds, fcc, [(0, 0, 0)]) // symmetry
    total = [a + number*b for a, b in zip(total, L)]

for row in reference:
    calculated = total[int(row["power"])]
    residual = calculated - Fraction(row["source"])
    row.update(actual=calculated, residual=residual,
               status="match" if abs(residual) <= Fraction(row["tolerance"]) else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
