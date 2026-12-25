"""Compare with Yamada, Suzuki and Suga, Phys. Rev. B 102, 024415 (2020), Figs. 2 and 3.

The top panels show the ground-state energy E against λ, from the series summed through
order 6 or 7. A curve is named θ_order, with θ in degrees. The text calls E the energy per
unit cell. At λ = 0 every curve starts from half the energy of a dimer, so E is the
energy per spin.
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
    calculated = polyval(float(row["x"]), result[theta][:int(order)+1])
    residual = calculated - float(row["source"])
    row.update(actual=calculated, residual=residual,
               status="match" if abs(residual) <= float(row["tolerance"]) else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
