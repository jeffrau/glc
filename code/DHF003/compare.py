"""Compare with Schellenberger, Hörmann and Schmidt, Phys. Rev. B 106, 104403 (2022), Fig. 4.

The figure shows the weights I0, I1 and I2 of σᶻ on one site against J, with h = 1. There
is one curve for the series summed through each order from 1 to 7. In reference.csv the
power is that order and x is J.
"""
import csv
import json
import numpy as np

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

# No spin flip: the square of the mean value, as a series in J.
weights = {"I0": np.convolve(result["mean"], result["mean"])}
# GLC divides the other weights by the number of sites. Only one of the two sites in a cell
# carries the operator, so the weight of that site is twice as large.
weights["I1"] = 2*np.mean(result["one"], axis=0)
weights["I2"] = 2*np.mean(result["two"], axis=0)

for row in reference:
    J, order = float(row["x"]), int(row["power"])
    calculated = np.polynomial.polynomial.polyval(J, weights[row["observable"]][:order+1])
    residual = calculated - float(row["source"])
    row.update(actual=calculated, residual=residual,
               status="match" if abs(residual) <= float(row["tolerance"]) else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
