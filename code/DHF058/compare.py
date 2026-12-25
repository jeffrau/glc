"""Compare with Honecker and Brenig, Phys. Rev. B 63, 144416 (2001).

Terms of the triplet energy Δ(k)/J' in j1 = J1/J' and j2 = J2/J', where k counts squares:
  eq5_cosr  coefficient of cos(rk) through third order, Eq. (5)
  eq7_zero  Δ(0) through fifth order, Eq. (7)
  eq8_pi    Δ(π) through fifth order, Eq. (8)
"power" is the total degree n. The end of the name gives the power m of j2, so a row is the
coefficient of j1^(n-m) j2^m. GLC gives the hopping amplitudes of the triplet at fixed j2/j1.
"""
import csv
import json
from fractions import Fraction
import numpy as np

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

# The energy is Σ_r c_r exp(ikr), so hops by r and by -r add up to the coefficient of cos(rk).
cosines = np.zeros((len(result), 6, 6))  # value of j2/j1, r, total degree
for i, run in enumerate(result):
    for r, c in run["hopping"]:
        cosines[i, abs(r)] += c

# Separate the powers of j2/j1. The first index becomes the power of j2.
powers = np.vander([run["j2/j1"] for run in result], increasing=True)
terms = np.linalg.solve(powers, cosines.reshape(6, -1)).reshape(6, 6, 6)

series = {}
for m in range(6):
    for r in range(4):
        series[f"eq5_cos{r}_j2^{m}"] = terms[m, r, :4]
    series[f"eq7_zero_j2^{m}"] = terms[m].sum(axis=0)
    series[f"eq8_pi_j2^{m}"] = (-1.0)**np.arange(6) @ terms[m]

for row in reference:
    calculated = series[row["observable"]][int(row["power"])]
    residual = calculated - float(Fraction(row["source"]))
    row.update(actual=calculated, residual=residual,
               status="match" if abs(residual) <= float(row["tolerance"]) else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")

printed = {(row["observable"], int(row["power"])) for row in reference}
others = [abs(x) for name, values in series.items() for n, x in enumerate(values)
          if (name, n) not in printed]
print("Largest term that the paper does not have:", max(others))
