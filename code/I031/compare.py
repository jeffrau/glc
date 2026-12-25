"""Compare with Singh, Phys. Rev. B 47, 12337 (1993), Table I.

The table lists the coefficients of xⁿ in S(r) = N(r) <Sˣ_0 Sˣ_r + Sʸ_0 Sʸ_r>, Eq. (2), where
N(r) is the number of displacements equivalent to r = (a, b) by symmetry. The observable
S_a_b is this sum over all of them. The x and y parts are equal.

Five entries, all along the axes or at (3, 2), miss the calculated value by 0.51 to 0.54 of the
last printed digit, slightly more than rounding allows.
"""
import csv
import json

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

series = {}
for (x, y, _), correlation in result:
    a, b = max(abs(x), abs(y)), min(abs(x), abs(y))
    total = series.setdefault(f"S_{a}_{b}", [0]*len(correlation))
    for n, c in enumerate(correlation):
        total[n] += 2*c

for row in reference:
    calculated = series[row["observable"]][int(row["power"])]
    residual = calculated - float(row["source"])
    row.update(actual=calculated, residual=residual,
               status="match" if abs(residual) <= float(row["tolerance"]) else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
