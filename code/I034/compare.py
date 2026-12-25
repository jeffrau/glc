"""Compare with Singh and Huse, Phys. Rev. Lett. 68, 1766 (1992), Table I.

The table lists, in powers of J⊥, the ground-state energy per spin E0 of H = 4 Σ S_i·S_j,
the order parameter M = <σᶻ_0> and the structure factor S of Eq. (5), with Pauli matrices
in the local axes. reproduce.py calculates the same quantities, so nothing is converted.
"""
import csv
import json

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

for row in reference:
    calculated = result[row["model"]][row["observable"]][int(row["power"])]
    residual = calculated - float(row["source"])
    row.update(actual=calculated, residual=residual,
               status="match" if abs(residual) <= float(row["tolerance"]) else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
