"""Compare with Iyer, Srednicki and Rigol, Phys. Rev. E 91, 062142 (2015), Fig. 2(a,b).

The NLCE curves (green diamonds) show the size of the relative error of the energy,
    δE_l = (E_l - E)/E,
where l is "the number of sites of the largest cluster" and E is the exact energy per site of
the infinite chain. E02 is panel (a), T = 0.2, and E10 is panel (b), T = 1. The figure has
logarithmic axes, so the reference file holds log10|δE_l|. The column "x" is l.

With l as the number of sites no point agrees. The last line printed takes l + 1 sites instead,
as if l were the number of bonds.
"""
import csv
import json
from math import cos, exp, log10, pi

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

def exact(T, N=1000):
    """Energy per site of the infinite chain: the average over k of ε/(e^(ε/T) + 1), ε = -2 cos k."""
    levels = [-2*cos(2*pi*j/N) for j in range(N)]
    return sum(e/(exp(e/T) + 1) for e in levels)/N

def log_error(sites, T):
    E = result["energy"][sites - 1][result["T"].index(T)]  # The list starts at one site.
    return log10(abs(E/exact(T) - 1))

one_more = 0
for row in reference:
    l, T, source, tolerance = int(row["x"]), float(row["T"]), float(row["source"]), float(row["tolerance"])
    calculated = log_error(l, T)
    residual = calculated - source
    row.update(actual=calculated, residual=residual,
               status="match" if abs(residual) <= tolerance else "mismatch")
    one_more += abs(log_error(l + 1, T) - source) <= tolerance

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
print("With l + 1 sites,", one_more, "of", len(reference), "would agree")
