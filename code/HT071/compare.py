"""Compare with Lindner and Auerbach, Phys. Rev. B 81, 054512 (2010), Table I.

The table lists the moments of the current at infinite temperature, Eq. (68),
    μ_k = (2/2ᴺ) Tr(Jx Lᵏ Jx) = 2 Tr(Jx Lᵏ Jx)/Tr(1),
in units J = 1 and unit charge. The factor of two comes from the anticommutator in Eq. (33).
The paper's traces are for 16 sites with periodic boundaries. They have finite-size errors
from k = 8 on, so only k = 0 to 6 are compared.
"""
import csv
import json

with open("result.json") as f:
    moments = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

for row in reference:
    calculated = 2*moments[int(row["power"])]
    residual = calculated - int(row["source"])
    row.update(actual=calculated, residual=residual,
               status="match" if residual == 0 else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
