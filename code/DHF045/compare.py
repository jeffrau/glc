"""Compare with Tomishige, Nasu and Koga, Phys. Rev. B 97, 094403 (2018), text beside Fig. 5.

The paper finds that a triplet stays on one bond, where it forms a bonding and an
antibonding state with energies
    Δ±/JH = 1 ± 1/(2λ) + 3/(8λ²),  λ = JH/JK.
"lower" is Δ- and "upper" is Δ+. The power counts 1/λ = JK/JH.
"""
import csv
import json
from fractions import Fraction
import numpy as np

with open("result.json") as f:
    bands = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

# At each momentum there are two threefold levels, which split at first order.
levels = np.array([sorted((b["energy"] for b in point["branches"]), key=lambda e: e[1])
                   for point in bands])
print("largest change with momentum:", abs(levels - levels[0]).max())
series = {"lower": levels[0, 0], "upper": levels[0, 1]}

for row in reference:
    calculated = series[row["observable"]][int(row["power"])]
    residual = calculated - Fraction(row["source"])
    row.update(actual=calculated, residual=residual,
               status="match" if abs(residual) <= float(row["tolerance"]) else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
