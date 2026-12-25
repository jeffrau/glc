"""Compare with Rapaport, J. Phys. C 5, 2813 (1972), Tables A1-A4, for bond and site impurities.

yB, yS   Tables A1 and A2. Coefficients of pⁿ in the susceptibility kTχ/μ0² per spin, at fixed
         w = tanh(J/kT). They come from result.json without a change.
four     Tables A3 and A4. Coefficients of wⁿ in ∂⁴ ln Z/∂L⁴ per spin, L = μ0 H/kT, at fixed p:
             -2 + Σ_g (g; fcc) P(g) L(g),
         as in Eq. (4.10) of part I, J. Phys. C 5, 1830 (1972).
(g; fcc)  number of ways per site to place the graph g on the lattice,
P(g)      probability that nothing is missing: pᵉ for a graph with e bonds, or pᵛ⁻¹ for v sites,
          where the first site has a spin already because the result is per spin,
L(g)      fourth derivative of g, plus 2 for each site and minus L of every smaller graph inside g.
"""
import csv
import json
from fractions import Fraction
from functools import cache

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

series = {}
for i, w in enumerate(result["w"]):
    # Clusters of n bonds come with pⁿ. Clusters of n + 1 sites come with pⁿ too, because one is
    # occupied for certain.
    series[f"fccw{100*w:.0f}", "yB"] = [result["bond"][str(n)][i] for n in range(5)]
    series[f"fccw{100*w:.0f}", "yS"] = [result["site"][str(n + 1)][i] for n in range(4)]

def in_w(series):
    """Substitute K = w + w³/3 + w⁵/5 + ... in a series in K = J/kT."""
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
def fcc(r):
    """The twelve neighbours of a site."""
    x, y, z = r
    return {(x+a, y+b, z+c) for a in (-1, 0, 1) for b in (-1, 0, 1) for c in (-1, 0, 1)
            if abs(a) + abs(b) + abs(c) == 2}

graphs = []
for run in result["graphs"]:  # Smaller graphs come first.
    bonds = run["bonds"]
    sites = range(1 + max(max(bond) for bond in bonds))
    # The neighbours of each site within the graph.
    inside = {i: {j for j in sites if [i, j] in bonds or [j, i] in bonds} for i in sites}
    # Placements that differ only by a symmetry of the graph count once.
    symmetry = placements(bonds, inside.get, sites)
    L = in_w(run["fourth derivative"])
    L[0] += 2*len(sites)
    for g in graphs:
        number = placements(g["bonds"], inside.get, sites) // g["symmetry"]
        L = [a - number*b for a, b in zip(L, g["L"])]
    graphs.append({"bonds": bonds, "L": L, "symmetry": symmetry,
                   "e": len(bonds), "v": len(sites),
                   "number": placements(bonds, fcc, [(0, 0, 0)]) // symmetry})

for tenths in (9, 7, 5, 3):
    p = Fraction(tenths, 10)
    for law in ("bond", "site"):
        fourth = [-2, 0, 0, 0, 0]
        for g in graphs:
            P = p**g["e"] if law == "bond" else p**(g["v"] - 1)
            fourth = [a + g["number"]*P*b for a, b in zip(fourth, g["L"])]
        series[f"{law}{tenths}", "four"] = fourth

for row in reference:
    calculated = Fraction(series[row["model"], row["observable"]][int(row["power"])])
    residual = calculated - Fraction(row["source"])
    if row["observable"] != "four":  # from floating-point numbers
        calculated, residual = float(calculated), float(residual)
    row.update(actual=calculated, residual=residual,
               status="match" if abs(residual) <= Fraction(row["tolerance"]) else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
