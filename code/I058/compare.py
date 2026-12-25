"""Compare with Oitmaa, Phys. Rev. B 92, 020405(R) (2015), Table II.

The table has the coefficients of λ^n in the energy per spin of the Néel phase, for n even and
α = 0.30, 0.35 and 0.38. The odd coefficients vanish. GLC gives the same coefficients.

Two values at α = 0.35 disagree. The calculated λ⁴ coefficient has the printed size and the
opposite sign. The printed λ⁸ coefficient repeats that number without its minus sign, and the
calculated one is 0.000139.
"""
import csv
import json

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

for row in reference:
    calculated = result[row["model"]][int(row["power"])]  # the model is α
    residual = calculated - float(row["source"])
    row.update(actual=calculated, residual=residual,
               status="match" if abs(residual) <= float(row["tolerance"]) else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
