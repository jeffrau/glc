"""Compare with Zheng, Kotov and Oitmaa, Phys. Rev. B 57, 11439 (1998), Table I.

  energy  ground-state energy per spin, E_0/(N J⊥)
  gap     triplet energy at k = π along the ladder, ε_u(π)/J⊥
Both are series in 1/y1 = J∥/J⊥, printed with ten digits. The triplet energy is
ε(k) = Σ_r t_r exp(i k r), with t_r the hopping by r rungs, so the gap is Σ_r (-1)^r t_r.
"""
import csv
import json
import numpy as np

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

series = {}
for model, data in result.items():
    series[model, "energy"] = data["energy"]
    series[model, "gap"] = sum((-1)**abs(r) * np.array(t) for r, t in data["hopping"])

for row in reference:
    calculated = series[row["model"], row["observable"]][int(row["power"])]
    residual = calculated - float(row["source"])
    row.update(actual=calculated, residual=residual,
               status="match" if abs(residual) <= float(row["tolerance"]) else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
