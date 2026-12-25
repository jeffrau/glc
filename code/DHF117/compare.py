"""Compare with Arlego and Brenig, arXiv:cond-mat/0509371 (2005).

  energy  ground-state energy per tetrahedron over J1 at a = 0, Eq. (6)
  cos l   coefficient of cos(lk) in the triplet energy ω(k, b), Eq. (9)
The paper prints both as exact fractions through b⁷. The triplet energy does not depend on a.
"""
import csv
import json
from fractions import Fraction

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

series = {"energy": result["energy"]}
for distance, amplitude in result["hopping"]:
    # ω(k) = Σ_r t_r exp(ikr). The amplitudes for r and -r are equal and make one cosine.
    factor = 1 if distance == 0 else 2
    series[f"cos {abs(distance)}"] = [factor*t for t in amplitude]

for row in reference:
    calculated = series[row["observable"]][int(row["power"])]
    residual = calculated - float(Fraction(row["source"]))
    row.update(actual=calculated, residual=residual,
               status="match" if abs(residual) <= float(row["tolerance"]) else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
