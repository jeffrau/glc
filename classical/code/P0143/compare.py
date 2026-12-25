"""Compare with Butera and Comi, Phys. Rev. B 62, 14837 (2000), Section II.

The paper prints, in powers of v = tanh β,
    χ = Σ_x <s(0) s(x)>,   μ₂ = Σ_x x² <s(0) s(x)>.                                 (2), (3)
The distance between nearest neighbours is one on both lattices.
"""
import csv
import json
from fractions import Fraction
import numpy as np

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

def in_v(a):
    """Rewrite a series in β as a series in v = tanh β, using β = v + v³/3 + v⁵/5 + ..."""
    total = [Fraction(0)]*len(a)
    for c in reversed(a):  # Multiply by β and add the next coefficient.
        total = [c] + [sum(total[n-j]/j for j in range(1, n+1, 2)) for n in range(1, len(a))]
    return total

# The lattice vectors used in reproduce.py. Each one joins nearest neighbours.
vectors = {
    "sc_ising": [[1, 0, 0], [0, 1, 0], [0, 0, 1]],
    "bcc_ising": [[-1, 1, 1], [1, -1, 1], [1, 1, -1]],
}
series = {}
for name, a in vectors.items():
    correlations = result[name]["correlations"]
    # The separations are listed as (n1, n2, n3), for the vector n1 a1 + n2 a2 + n3 a3.
    r = np.array([n for n, _ in correlations]) @ a
    r2 = np.sum(r**2, axis=1) / np.sum(np.square(a[0]))
    mu2 = r2 @ np.array([c for _, c in correlations])
    series[name, "chi"] = in_v([Fraction(c) for c in result[name]["T chi"]])
    series[name, "mu2"] = in_v(mu2.tolist())

for row in reference:
    calculated = series[row["model"], row["observable"]][int(row["power"])]
    residual = calculated - Fraction(row["source"])
    row.update(actual=calculated, residual=residual,
               status="match" if abs(residual) <= Fraction(row["tolerance"]) else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
