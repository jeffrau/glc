"""Compare with Butera and Comi, Phys. Rev. B 50, 3052 (1994), Tables I–III.

The tables list <S_0·S_x> for nearest neighbours and the moments Σ_x |x|^l <S_0·S_x>
with l = 0 (the susceptibility) and 2, in powers of β.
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
m2 = [0]*10
for (x, y, _), correlation in result["correlations"]:
    r2 = x*x + x*y + y*y  # Lattice vectors (1, 0) and (1/2, √3/2).
    for n, c in enumerate(correlation):
        m2[n] += 2 * r2 * c

series = {("tri_rot", "nn"): nn, ("tri_rot", "chi"): chi, ("tri_rot", "mu2"): m2}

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
