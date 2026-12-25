"""Compare with McKenzie, Domb and Hunter, J. Phys. A 15, 3909 (1982), Eq. (3).

The equation gives 3χ₀ = Σ_r <S_0·S_r> in powers of K, three times the response of one component.
The hyper-fcc values are the corrected ones from J. Phys. A 16, 4427 (1983).
"""
import csv
import json
from fractions import Fraction

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

series = {(lattice, "chi"): [3*Fraction(c) for c in chi] for lattice, chi in result.items()}

for row in reference:
    calculated = series[row["model"], row["observable"]][int(row["power"])]
    residual = calculated - Fraction(row["source"])
    row.update(actual=calculated, residual=residual,
               status="match" if abs(residual) <= Fraction(row["tolerance"]) else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
