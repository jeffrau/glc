"""Compare with Suzuki, Yamada and Suga, Phys. Rev. B 103, 224425 (2021), Fig. 7.

The top panels show the ground-state energy E against t. The series in λ = t/(1 - 2t) is
summed through order 6 or 7, and multiplied by 1 - 2t to give the energy of H,
    E(t) = (1 - 2t) Σ_n e_n λⁿ.
A curve is named θ_order, with θ in units of π. The text calls E the energy per unit cell.
At t = 0 the curves start from half the energy of a dimer, so E is the energy per spin.
"""
import csv
import json
from numpy.polynomial.polynomial import polyval

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

for row in reference:
    theta, order = row["model"].split("_")
    t = float(row["x"])
    calculated = (1 - 2*t) * polyval(t/(1 - 2*t), result[theta][:int(order)+1])
    residual = calculated - float(row["source"])
    row.update(actual=calculated, residual=residual,
               status="match" if abs(residual) <= float(row["tolerance"]) else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
