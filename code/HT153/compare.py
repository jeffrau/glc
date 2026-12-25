"""Compare with Ditzian, Phys. Lett. A 34, 409 (1971), Eq. (3).

    <σˣ_0(t) σˣ_0(0)> = 1 + Σ_n a_n(K) (-iJt/ħ)ⁿ,  so a_n = M_n/n!.
Only a_2 agrees. GLC gives twice the printed a_1, a_3, a_5 and a_7, and 1/12 of the printed a_4.

The printed series do not fit together. Detailed balance fixes the first term of each odd
coefficient, a_{n-1} = (n/2) a_n(0) K + ... With the printed a_2(0) = 6 this gives a_1 = 6K, not 3K.
With the printed a_4(0) = 336 it gives a_3 = 672K, not 28K. GLC has a_4(0) = 28 and a_3 = 56K.
"""
import csv
import json
from fractions import Fraction
from math import factorial

with open("result.json") as f:
    moments = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

for row in reference:
    n = row["observable"].removeprefix("a")
    calculated = Fraction(moments[n][int(row["power"])])/factorial(int(n))
    residual = calculated - Fraction(row["source"])
    row.update(actual=calculated, residual=residual,
               status="match" if abs(residual) <= Fraction(row["tolerance"]) else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
