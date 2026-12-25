"""Compare with Bernu et al., Phys. Rev. B 101, 140403(R) (2020), Eq. (3), at J1 = 1.

    ln Z = ln 2 + Σ Q_{n,k} h²ᵏ βⁿ  per spin.
The authors' data file holds these series with θ = tanh(βh/2) in place of h. reference.csv
lists their expansion in powers of h. "Q_h4" with power n is the coefficient of h⁴βⁿ.
"""
import csv
import json
from fractions import Fraction
from math import factorial

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

for row in reference:
    n = int(row["power"])
    m = int(row["observable"].removeprefix("Q_h"))
    # The kth derivative of ln Z is k! times the coefficient of the kth power.
    if m <= 2:
        calculated = Fraction(result["h²"][m][n]) / factorial(m)
    elif m == 4:
        calculated = Fraction(result["h⁴"][m][n]) / factorial(m)
    else:
        calculated = Fraction(result["J1⁷"][n-m][n]) / factorial(n-m)

    residual = calculated - Fraction(row["source"])
    row.update(actual=calculated, residual=residual,
               status="match" if residual == 0 else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
