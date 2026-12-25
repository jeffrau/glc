"""Compare with Wagner and Brenig, Phys. Rev. B 108, 115131 (2023), Fig. 2.

The figure shows the one-triplet energy E(k) at J1 = 0.1 J⊥ for κ = J2/J1 = 0.1, 0.5 and 0.9.
Here the model is named by κ. The path has straight lines between Γ = (0, 0), M = (π, 0),
K = (π, π) and Γ. Each takes one unit of x. The reference values are the points that make up
the curves in the vector graphic. The tolerance is half the width of the drawn line.
"""
import csv
import json
import numpy as np

J1 = 0.1

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

for row in reference:
    x = float(row["x"])
    if x <= 1:
        k = np.pi*np.array([x, 0])
    elif x <= 2:
        k = np.pi*np.array([1, x - 1])
    else:
        k = np.pi*np.array([3 - x, 3 - x])

    # E(k) = Σ_r t_r cos(k·r) with t_r a series in J1.
    calculated = sum(np.polynomial.polynomial.polyval(J1, t) * np.cos(k @ r)
                     for r, t in result[row["model"]])
    residual = calculated - float(row["source"])
    row.update(actual=calculated, residual=residual,
               status="match" if abs(residual) <= float(row["tolerance"]) else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
