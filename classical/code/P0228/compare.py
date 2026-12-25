"""Compare with Butera, Comi and Marchesini, Phys. Rev. B 33, 4725 (1986), Table I.

With G(r) = <cos(θ_0 - θ_r)> = <S_0·S_r>, the table lists the coefficients of βⁿ in
    NN    G for nearest neighbours ("near" in reference.csv),
    χ     1 + Σ_r G(r), Eq. (3.4),
    m_t   Σ_r |r|ᵗ G(r), Eq. (3.5), for t = -1, -1/2, 1/2, 1 and 2,
where the sums leave out r = 0. NN and χ are compared through β¹⁵ and the moments through β¹⁰.
"""
import csv
import json
from fractions import Fraction
from math import hypot

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

series = {}

# There are two bonds per spin, so <S_0·S_r> = (1/2) d(log Z)/dβ for nearest neighbours.
log_Z = [Fraction(c) for c in result["log Z"]]
series["near"] = [n*log_Z[n]/2 for n in range(1, len(log_Z))]

# S_0·S_r has two equal components, so it is twice the correlation of Sˣ.
series["chi"] = [2*Fraction(c) for c in result["T chi"]]
for name, t in [("negone", -1), ("neghalf", -1/2), ("half", 1/2), ("one", 1), ("two", 2)]:
    series[name] = [sum(2 * hypot(x, y)**t * correlation[n]
                        for (x, y, _), correlation in result["correlations"] if x or y)
                    for n in range(11)]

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
