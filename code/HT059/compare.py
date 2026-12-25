"""Compare with Reeve, Betts and Rogiers, J. Phys. C 10, 1941 (1977), Eqs. (2.1) to (2.4).

Eqs. (2.1) to (2.3) give ln Z and Y/p in powers of K. Each coefficient is a polynomial in p, and the
reference is its value at p = 1.
Eq. (2.4) gives Y at K = 0.65 in powers of p.
Two printed terms cause the mismatches.
Eq. (2.1), p²K⁶: isolated pairs contribute 4 ln cosh(K/2) = K²/2 - K⁴/48 + K⁶/720. Printed 1/120.
Eq. (2.3), p⁷K⁷: the coefficient of pⁿKⁿ is the number of self-avoiding walks of n steps over 2ⁿ.
The triangular lattice has 51882 for n = 7, which gives 405 21/64. Printed 405 45937/140000.
"""
import csv
import json
from fractions import Fraction

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

square, triangular = result["square"], result["triangular"]
series = {("sq", "logZ"): square["lnZ"],
          ("tri", "logZ"): triangular["lnZ"],
          ("tri", "Y"): triangular["Y"],
          ("tri", "density"): [0] + triangular["Y at K=0.65"]}  # starts at p¹

for row in reference:
    calculated = series[row["model"], row["observable"]][int(row["power"])]
    residual = calculated - float(Fraction(row["source"]))
    row.update(actual=calculated, residual=residual,
               status="match" if abs(residual) <= float(row["tolerance"]) else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
