"""Compare with Brenig and Grzeschik, Phys. Rev. B 69, 064420 (2004), Eq. (3) and Appendix B.

  E     ground-state energy per spin, Eq. (3)
  t_lm  amplitudes in the triplet dispersion, Eq. (B1),
            E_T(k) = t00 + t10 (cos kx + cos ky) + t11 cos kx cos ky + t20 (cos 2kx + cos 2ky) + ...
        with cos(l kx) cos(m ky) + cos(m kx) cos(l ky) at t_lm for l ≠ m, except for t31 (below)
Every quantity is a polynomial in j1 and j2. The reference file has the products multiplied out.
At order 5 only the terms with j2 = 0 are compared.

The printed t10, Eq. (B3), is half of the calculated one. The paper's own Fig. 3(a) needs the
larger value. To first order the gap at k = 0 is 1 + 2 t10, and the figure has it closing at
j1 = 3/4 for j2 = 0. That takes t10 = -2 j1/3, while Eq. (B3) starts with -j1/3.
"""
import csv
import json
from fractions import Fraction
import numpy as np

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

for row in reference:
    n = int(row["power"])
    m = int(row["observable"][-1])  # the power of j2
    if row["model"] == "E":
        points = [[ratio, series[n]] for ratio, series in result["energy"]]
    else:
        # Hops by (±l, ±m) together make cos(l kx) cos(m ky).
        shift = [int(digit) for digit in row["model"][1:]]
        points = [[ratio, sum(t[n] for r, t in hopping if [abs(r[0]), abs(r[1])] == shift)]
                  for ratio, hopping in result["hopping"] if n < 5 or ratio == 0]
        if row["model"] == "t31":
            # Eq. (B1) has t31 cos kx cos ky (cos 2kx + cos 2ky - 1), which equals
            # t31 (cos 3kx cos ky + cos kx cos 3ky)/2.
            points = [[ratio, 2*value] for ratio, value in points]
    # At j1 = 1 the terms of order n are a polynomial of degree n in j2.
    ratios, values = np.array(points).T
    degree = min(n, len(points) - 1)
    calculated = np.linalg.lstsq(np.vander(ratios, degree + 1, increasing=True), values)[0][m]
    residual = calculated - float(Fraction(row["source"]))
    row.update(actual=calculated, residual=residual,
               status="match" if abs(residual) <= float(row["tolerance"]) else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
