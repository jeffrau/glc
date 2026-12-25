"""Compare with Zheng, Hamer and Singh, Phys. Rev. Lett. 91, 037206 (2003), Fig. 1, at λ = 0.27.

  S            integrated structure factor S(k), solid line
  outside_one  40 (1 - S_1p/S), the weight outside the one-triplet states, dotted line
The horizontal axis is x = kd/π. The points were read from the lines in the figure and the
tolerance is the drawing resolution. The paper uses S⁻⁺ = 2 S^zz and counts per dimer.
GLC gives S^zz per spin, so both weights are multiplied by 4.
"""
import csv
import json
import numpy as np

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

powers = 0.27**np.arange(12)
S, S1 = (dict(zip(result["x"], 4*np.array(result[name]) @ powers)) for name in ["S", "S1"])

for row in reference:
    x = float(row["x"])
    calculated = S[x] if row["observable"] == "S" else 40*(1 - S1[x]/S[x])
    residual = calculated - float(row["source"])
    row.update(actual=calculated, residual=residual,
               status="match" if abs(residual) <= float(row["tolerance"]) else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
