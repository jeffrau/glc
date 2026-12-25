"""Compare with Butera, Cabassi, Comi and Marchesini, Comput. Phys. Commun. 44, 143 (1987), p. 156.

The test run prints the susceptibility Σ_x <S_0·S_x> (case 1) and <S_0·S_x> for nearest
neighbours (case 2), in powers of β.
"""
import csv
import json
from fractions import Fraction

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

# There are three bonds per spin, so <S_0·S_x> = (1/3) d(log Z)/dβ for nearest neighbours.
log_Z = [Fraction(c) for c in result["log Z"]]
nn = [n*log_Z[n]/3 for n in range(1, len(log_Z))]

# S_0·S_x has two equal components, so it is twice the correlation of Sˣ.
chi = [2*Fraction(c) for c in result["T chi"]]

series = {("tri_rot", "nn"): nn, ("tri_rot", "chi"): chi}

for row in reference:
    calculated = series[row["model"], row["observable"]][int(row["power"])]
    residual = calculated - Fraction(row["source"])
    row.update(actual=calculated, residual=residual,
               status="match" if abs(residual) <= Fraction(row["tolerance"]) else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
