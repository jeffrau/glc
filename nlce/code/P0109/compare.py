"""Compare with Yang and Schmidt, EPL 94, 17004 (2011), inset of Fig. 2(a).

The inset shows the exact ground-state energy per site minus the energy from chains of up to
n = 8, 9, 10 and 11 sites. The points in reference.csv were taken from the PDF drawing. The
paper's energy from the chains is the exact energy minus the plotted difference, with
    e(J) = -(1/π) ∫ dk √(1 + J² - 2J cos k),  0 < k < π.
"""
import csv
import json
import numpy as np

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

def exact(J):
    k = (np.arange(200_000) + 1/2)*np.pi/200_000
    return -np.mean(np.sqrt(1 + J*J - 2*J*np.cos(k)))

energy = dict(zip(result["J"], result["energy"]))
for row in reference:
    J, n = float(row["x"]), int(row["power"])
    published = round(exact(J) - float(row.pop("difference")), 7)
    calculated = energy[J][n - 1]
    residual = calculated - published
    row.update(source=published, actual=calculated, residual=residual,
               status="match" if abs(residual) <= float(row["tolerance"]) else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
