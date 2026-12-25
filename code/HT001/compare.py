"""Compare with Baker, Rushbrooke and Gilbert, Phys. Rev. 135, A1272 (1964), Eq. (3.5).

The equation gives log Z per spin for the chain,
    log Z = log 2 + Σ a_n Kⁿ/n! + (βμH)² Σ b_n Kⁿ/n! + ...,  K = βJ/2.
In reference.csv a_n is "log_partition" and b_n is "field_squared". From a_14 on, the paper
rounds to 9-11 digits and the tolerance is half of the last one.
"""
import csv
import json
from fractions import Fraction
from math import factorial

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

log_Z = [Fraction(c) for c in result["log Z"]]
chi = [Fraction(c) for c in result["chi"]]

# The field couples as -h Σ Sᶻ with h = 2μH. It adds βχh²/2 = (βμH)² 2χ/β to log Z.
field = [2*c for c in chi[1:]]

series = {"log_partition": [factorial(n)*c for n, c in enumerate(log_Z)],
          "field_squared": [factorial(n)*c for n, c in enumerate(field)]}

for row in reference:
    calculated = series[row["observable"]][int(row["power"])]
    residual = calculated - Fraction(row["source"])
    row.update(actual=calculated, residual=residual,
               status="match" if abs(residual) <= Fraction(row["tolerance"]) else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
