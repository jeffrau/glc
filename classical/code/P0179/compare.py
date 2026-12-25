"""Compare with Yousif and Bowers, J. Phys. A 17, 3389 (1984), Tables 1 and 2.

The tables give, as polynomials in S(S+1), the coefficients per spin in Eqs. (2) and (3),
    kTχ = (11/24) Σ b_n(S) Kⁿ,  C = K² d²(ln Z)/dK² = Σ c_n(S) Kⁿ.
The factor 11/24 makes b_0 = 1 for S = 1. reference.csv holds the values at S = 1 and
3/2, so that "mixedsq3" is the square lattice with 2S = 3.
"""
import csv
import json
from fractions import Fraction

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

series = {}
for model, run in result.items():
    series[model, "chi"] = [c / (11/24) for c in run["T chi"]]
    series[model, "cv"] = [n*(n-1)*c for n, c in enumerate(run["ln Z"])]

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
