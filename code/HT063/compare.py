"""Table I. Convert each ordinary coefficient to the paper's (β/4)^n/n! convention."""
import csv
import json
from fractions import Fraction
from math import factorial

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    rows = list(csv.DictReader(f))

# Q = (2/3, 1/3) in reciprocal lattice units. Opposite displacements cancel the sine.
s, moment = [0]*14, [0]*14
for (a, b, _), correlation in result["pairs"]:
    cosine = 1 if (2*a + b) % 3 == 0 else Fraction(-1, 2)
    for n, c in enumerate(correlation):
        s[n] += cosine * Fraction(c)
        moment[n] += (a*a + a*b + b*b) * cosine * Fraction(c)

# 4ξ² = moment / S(Q) as a series through the same order.
length = []
for n, value in enumerate(moment):
    length.append((value - sum(s[k]*length[n-k] for k in range(1, n+1))) / s[0])
series = {"4S": [4*x for x in s], "4xi2": length,
          "chi": list(map(Fraction, result["chi"])), "4E": [4*Fraction(x) for x in result["energy"]]}

for row in rows:
    n, observable = int(row["power"]), row["observable"]
    value = series[observable][n] * factorial(n) * 4**n
    residual = value - Fraction(row["source"])
    row.update(actual=value, residual=residual,
               status="match" if abs(residual) <= Fraction(row["tolerance"]) else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, rows[0])
    writer.writeheader()
    writer.writerows(rows)
