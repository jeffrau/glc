"""Compare with Moore, Jasnow and Wortis, Phys. Rev. Lett. 22, 940 (1969), Table I.

The table lists the moments Σ_r (r/a)^t <σ_0 σ_r> of Eq. (4) in powers of v = tanh K, with
t = 0 (the susceptibility) and t = 2. Here a is the distance between nearest neighbours.
A footnote warns that the two fcc coefficients at order 12 may be wrong.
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
    """Rewrite a series in K as a series in v = tanh K, using K = v + v³/3 + v⁵/5 + ..."""
    total = [Fraction(0)]*len(a)
    for c in reversed(a):  # Multiply by K and add the next coefficient.
        total = [c] + [sum(total[n-j]/j for j in range(1, n+1, 2)) for n in range(1, len(a))]
    return total

# The lattice vectors used in reproduce.py. Each one joins nearest neighbours.
vectors = {
    "sc_ising": [[1, 0, 0], [0, 1, 0], [0, 0, 1]],
    "bcc_ising": [[-1, 1, 1], [1, -1, 1], [1, 1, -1]],
    "fcc_ising": [[0, 1, 1], [1, 0, 1], [1, 1, 0]],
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
