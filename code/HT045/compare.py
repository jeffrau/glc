"""Compare with Rogiers, Grundke and Betts, Can. J. Phys. 57, 1719 (1979), Tables A1 and A2.

The tables list the coefficients e_n⁽ᵐ⁾ of the second and fourth moments, m = 2 and 4,
    μ_m = Σ_r rᵐ <σˣ_0 σˣ_r> = K Σ_n e_n⁽ᵐ⁾ Kⁿ,  n = 0, 1, 2, ...
In reference.csv, r2 and r4 are the two moments and power is n + 1. Eq. [1.6] of the paper has
K (1 + Σ e_n⁽ᵐ⁾ Kⁿ) with n from 1. That does not fit the tables, which start with e_0 = 2 on the
square and 3 on the triangular lattice. These are the first-order values, half the number of
neighbours, so the sum has to start at n = 0 without the 1.

Seven of the coefficients differ, by at most 7 parts in 10⁶. The paper marks rounded coefficients
with dots and says that e_n⁽⁴⁾ on the triangular lattice is known to only six figures. That may
explain six of the seven. The seventh, e_4⁽⁴⁾ = 7776.31875 on the triangular lattice, is printed as
exact. GLC gives 7776.2875, which is lower by 1/32. The cause is not known.
"""
import csv
import json

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

series = {}
for lattice, pairs in result.items():
    r2 = [0]*9
    r4 = [0]*9
    for (a, b, _), correlation in pairs:
        distance2 = a*a + b*b
        if lattice == "triangle":  # the lattice vectors are at 60 degrees
            distance2 += a*b
        for n, c in enumerate(correlation):
            r2[n] += distance2 * c
            r4[n] += distance2**2 * c
    series[lattice, "r2"] = r2
    series[lattice, "r4"] = r4

for row in reference:
    calculated = series[row["model"], row["observable"]][int(row["power"])]
    residual = calculated - float(row["source"])
    row.update(actual=calculated, residual=residual,
               status="match" if abs(residual) <= float(row["tolerance"]) else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
