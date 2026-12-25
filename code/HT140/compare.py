"""Compare with Hutak et al., preprint ICMP-26-03E (2026), Eq. (A1), spin one.

The paper expands per site, with J = 1,
    c(T) = Σ d_i βⁱ,  χ(T) = Σ c_i βⁱ,
and prints d11 = -76377321757/66134880 and c11 = 49904041/47239200.
GLC gives 449904041/47239200 for c11. The printed fraction seems to have lost its first digit.
"""
import csv
import json
from fractions import Fraction

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

for row in reference:
    calculated = Fraction(result[row["observable"]][int(row["power"])])
    residual = calculated - Fraction(row["source"])
    row.update(actual=calculated, residual=residual,
               status="match" if abs(residual) <= float(row["tolerance"]) else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
