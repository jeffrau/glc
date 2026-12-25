"""Compare with Collins and Hamer, Phys. Rev. B 78, 054419 (2008), Tables I and II.

Table I, at k = (π, π) ("pi") and (0, 0) ("zero") with kz = π:
  one, total  the structure factor S⁺⁻(k), Eq. (61), of one triplet and in full
Table II, two triplets with total momentum (π, π), in units of J2:
  singlet, triplet1, triplet2  distance below the two-triplet continuum
  quintet                      distance above it
"""
import csv
import json
from fractions import Fraction
import numpy as np

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

series = {}
for name in ["one_pi", "one_zero", "total_pi", "total_zero"]:
    # S⁺⁻ is the sum of the x and y parts. Each equals the calculated z part.
    series[name] = 2*np.array(result[name])

# The energy of one triplet is lowest at (π, π) and highest at (0, 0). For two triplets with
# total momentum (π, π) the terms of order λ cancel, and higher orders set the edges of the
# continuum: one triplet at each of these two momenta below, both at (π/2, π/2) above.
zero, corner, middle = [np.array(energy) for _, energy in result["triplet"]]
bottom, top = zero + corner, 2*middle

# Spins 0, 1 and 2 have 1, 3 and 5 states. The singlet and quintet levels are double, one
# for pairs along x and one along y. The two triplet levels split at order λ².
levels = {n: [np.array(e) for m, e in result["pairs"] if m == n] for n in (2, 3, 10)}
series["singlet"] = bottom - levels[2][0]
series["quintet"] = levels[10][0] - top
lower, upper = sorted(levels[3], key=lambda e: e[2])
series["triplet1"], series["triplet2"] = bottom - lower, bottom - upper

for row in reference:
    calculated = series[row["observable"]][int(row["power"])]
    residual = calculated - Fraction(row["source"])
    row.update(actual=calculated, residual=residual,
               status="match" if abs(residual) <= float(row["tolerance"]) else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
