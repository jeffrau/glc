"""Compare with Butera and Comi, Phys. Rev. B 47, 11969 (1993), Tables I–VI.

The tables list the coefficients of βʳ for C(x) = <s(0)·s(x)>, Eq. (2), and its moments, Eq. (3):
    I ("near"), II ("axis"), III ("diag")   C(x) for x = (0, 1), (0, 2) and (1, 1),
    IV ("chi"), V ("one"), VI ("two")       m⁽ˡ⁾ = Σ_x |x|ˡ C(x) for l = 0, 1 and 2.
Tables I and IV are compared through β²⁰ and the other four through β¹⁰.
Terms that vanish in Tables I–III are not listed.

Table I is cut off after 30 decimals and not rounded, so five of its entries are off by 0.60 to 0.81 of the
last digit, more than the allowed half. The entries of Table IV for β¹⁷ to β²⁰ are wrong by 1/32768,
1/16384, 1/8192 and 175/524288. The calculated values equal those of Arisue, Phys. Rev. E 79, 011107 (2009),
Table I.
"""
import csv
import json
from fractions import Fraction
from math import hypot

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

# There are two bonds per spin, so <s(0)·s(x)> = (1/2) d(log Z)/dβ for nearest neighbours.
log_Z = [Fraction(c) for c in result["log Z"]]
series = {"near": [r*log_Z[r]/2 for r in range(1, len(log_Z))]}

# s(0)·s(x) has two equal components, so it is twice the correlation of Sˣ.
series["chi"] = [2*Fraction(c) for c in result["T chi"]]
C = {(x, y): [2*c for c in correlation] for (x, y, _), correlation in result["correlations"]}
series["axis"] = C[0, 2]
series["diag"] = C[1, 1]
series["one"] = [sum(hypot(x, y) * c[r] for (x, y), c in C.items()) for r in range(11)]
series["two"] = [sum((x*x + y*y) * c[r] for (x, y), c in C.items()) for r in range(11)]

for row in reference:
    calculated = Fraction(series[row["observable"]][int(row["power"])])
    residual = calculated - Fraction(row["source"])
    row.update(actual=calculated, residual=residual,
               status="match" if abs(residual) <= Fraction(row["tolerance"]) else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
