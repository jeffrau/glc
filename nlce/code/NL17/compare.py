"""Compare with Haldar et al., Phys. Rev. X 11, 031062 (2021), Fig. 9(a).

Energy per site at the temperature T and the coupling κ (column "x"), summed through clusters
of 15 sites. The paper shows a point only if the last two orders, 14 and 15, differ by less
than 10⁻⁵ of the energy. The largest such difference is printed as a check.
"""
import csv
import json

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

change = 0
for row in reference:
    energy = result["energy"][result["kappa"].index(float(row["x"]))]
    at = result["T"].index(float(row["T"]))
    calculated = energy[14][at]  # The list starts at one site.
    change = max(change, abs(1 - energy[13][at]/calculated))

    residual = calculated - float(row["source"])
    row.update(actual=calculated, residual=residual,
               status="match" if abs(residual) <= float(row["tolerance"]) else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
print("largest relative change from order 14 to 15: %.3g" % change)
