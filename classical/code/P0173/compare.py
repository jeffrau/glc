"""Compare with Van Dyke and Camp, Phys. Rev. B 9, 3121 (1974), Table I.

The table gives h_n(S) in Eq. (2.4),
    χ = (m²/S²kT) Σ_r <Sᶻ_0 Sᶻ_r> = S(S+1) (m²/3S²kT) Σ_n h_n(S) Kⁿ,
as a polynomial in S(S+1). reference.csv holds its values at S = 1/2, 1 and 3/2, so that
"tri3" is the triangular lattice with 2S = 3.
"""
import csv
import json
from fractions import Fraction

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

h = {}
for model, total in result.items():
    S = Fraction(int(model[-1]), 2)
    h[model] = [3/(S*(S+1)) * Fraction(c) for c in total]

for row in reference:
    calculated = h[row["model"]][int(row["power"])]
    residual = calculated - Fraction(row["source"])
    row.update(actual=calculated, residual=residual,
               status="match" if residual == 0 else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
