"""Compare with McKenzie and Gaunt, J. Phys. A 13, 1015 (1980), Eqs. (1.5) and (1.6).

With h = mH/kT and v = tanh(J/kT), the paper prints the integers a_n in
    χ₀⁽²⁾ = ∂⁴(ln Z)/∂h⁴ = -2 (1 + a_1 v + a_2 v² + ...)
per site at h = 0. The derivative is not divided by 4!.

On the hyper-face-centred lattice a_9 disagrees. The calculated value is larger by 110592.
"""
import csv
import json
from fractions import Fraction

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

def in_v(a):
    """Rewrite a series in K as a series in v = tanh K, using K = v + v³/3 + v⁵/5 + ..."""
    total = [Fraction(0)]*len(a)
    for c in reversed(a):  # Multiply by K and add the next coefficient.
        total = [c] + [sum(total[n-j]/j for j in range(1, n+1, 2)) for n in range(1, len(a))]
    return total

series = {}
for model, lattice in [("m132m0", "hfcc"), ("m132m1", "hbcc")]:
    fourth = in_v([Fraction(c) for c in result[lattice]])
    series[model, "four"] = [c/-2 for c in fourth]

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
