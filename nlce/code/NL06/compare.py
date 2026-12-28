"""Compare with the curves in Hayre et al., Phys. Rev. B 87, 184423 (2013).

Magnetization over field (μ_B/T), heat capacity over R and entropy over R, per Yb.
A curve is either the sum through order n, or an Euler average over the last orders, Eq. (11),
    P3E = S0 + S1 + S2 + S3/2,  P4E = P3E + (S3 + S4)/4,
where S_n is the contribution of order n. The fourth-order thermal curves use
C/R and S/R at the plotted temperatures, including the single-ion term S0.
"""
import csv
import json
import numpy as np
import glc

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

for row in reference:
    run = result[row["model"]]
    at = run["T"].index(float(row["x"]))
    quantity = "M" if row["series"] == "M_over_h" else row["series"]
    order = int(row["power"])
    P = [run[quantity][k][at] for k in range(order + 1)]
    if row["method"] in ("Euler3", "Euler4"):
        calculated = glc.euler(increments=np.diff(P, prepend=0).tolist(), start=3)
    else:
        calculated = P[-1]
    if quantity == "M":
        calculated /= float(row["field"])  # tesla

    residual = calculated - float(row["source"])
    row.update(actual=calculated, residual=residual,
               status="match" if abs(residual) <= float(row["tolerance"]) else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
