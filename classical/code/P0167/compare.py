"""Compare with Fisher, Proc. R. Soc. A 254, 66 (1960), Eq. (37),
    χ = (2Nμ²/kT) [1 - 2 (J/kT)² + ...]
for N vertices with 2N magnetic spins. The bracket is kTχ/μ² per magnetic spin.
"""
import csv
import json
from fractions import Fraction

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

# GLC divides by all the spins, of which two in three are magnetic.
bracket = [Fraction(3, 2) * Fraction(c) for c in result["T chi"]]

for row in reference:
    calculated = bracket[int(row["power"])]
    residual = calculated - Fraction(row["source"])
    row.update(actual=calculated, residual=residual,
               status="match" if residual == 0 else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
