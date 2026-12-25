"""Compare with Hehn, van Well and Troyer, Comput. Phys. Commun. 212, 180 (2017), Table 1.

The table lists a_nm in  Tχ = (1/4) Σ a_nm (βJ1)ⁿ (βJ2)^m  per spin (the paper writes χ/β).
reference.csv has a_nm/4:
    grid_tri, "Tchi coupling^m"   "power" is n + m, the power of β
    triangle_J2, "susceptibility" the same series summed over m at J1 = 1 and J2 = -0.25, 0.5
                                  or 1. "power" is the power of β in χ, one more than in Tχ.
"""
import csv
import json
from fractions import Fraction
import numpy as np

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

grid = dict(result["triangular"])
J2 = np.array(list(grid))
T_chi = np.array(list(grid.values()))

# a[N][m] is the coefficient of J2^m at β^N, with J1 = 1. The last one, m = N, is a set of
# chains. Taking it from the chain leaves a polynomial of degree N - 1 for the fit.
chain, square = result["chain"], result["square"]
a = [[chain[0]]]
for N in range(1, 11):
    rest = T_chi[:, N] - chain[N]*J2**N
    a.append([*np.polynomial.polynomial.polyfit(J2, rest, N - 1), chain[N]])
for N in (11, 12):
    a.append({0: square[N], N: chain[N]})

for row in reference:
    N = int(row["power"])
    if row["observable"] == "susceptibility":
        calculated = grid[float(row["model"].removeprefix("triangle_"))][N - 1]
    else:
        calculated = a[N][int(row["observable"].removeprefix("Tchi coupling^"))]
    residual = calculated - Fraction(row["source"])
    row.update(actual=calculated, residual=residual,
               status="match" if abs(residual) <= float(row["tolerance"]) else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
