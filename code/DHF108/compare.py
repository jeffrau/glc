"""Compare with the Supplement of Ward et al., Phys. Rev. Lett. 118, 177202 (2017).

  ladder_bound  spin-1 bound state of two triplets, Eq. (S8)
  single        one triplet, Eq. (S5)
  continuum     lower edge of the two-triplet continuum, Eq. (S9)
The paper prints each energy over Jr as a sum of c_jn γⁿ cos(jq), with cos(jq/2) in Eq. (S9).
GLC gives the first two at a set of momenta. The edge follows from two triplets of equal momentum.
"""
import csv
import json
from fractions import Fraction
import numpy as np

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

def harmonics(points):
    """Coefficients c[n][j] of γⁿ cos(jq)."""
    q = 2*np.pi*np.array([q for q, _ in points])
    energy = np.array([series for _, series in points])
    # At order γⁿ one triplet moves at most n rungs, so j ≤ n. Eq. (S8) has the same form.
    return [np.linalg.lstsq(np.cos(np.outer(q, range(n + 1))), energy[:, n])[0] for n in range(4)]

bound = harmonics(result["bound state"])
single = harmonics(result["one triplet"])

for row in reference:
    n, j = int(row["power"]), int(row["observable"][-1])
    if row["model"] == "ladder_bound":
        calculated = bound[n][j]
    elif row["model"] == "single":
        calculated = single[n][j]
    else:
        # A triplet has its lowest energy at π. Two with total momentum q each have π + q/2, and
        # cos j(π + q/2) = (-1)^j cos(jq/2).
        calculated = 2*(-1)**j * single[n][j]
    residual = calculated - float(Fraction(row["source"]))
    row.update(actual=calculated, residual=residual,
               status="match" if abs(residual) <= float(row["tolerance"]) else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
