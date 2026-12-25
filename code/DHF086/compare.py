"""Compare with Hörmann and Schmidt, SciPost Phys. 15, 097 (2023).

  gap        coefficients of hⁿ in the gap of a single flipped spin, Eq. (91)
  bound_gap  the same for the lower bound state of two flipped spins, Eq. (92)

Five digits are printed. The paper says that they are the first five and not rounded. But they
are those of rounded values, except at h⁴ in Eq. (92), where -22.916667 was cut off to -22.916.
The tolerance is therefore one unit in the last printed digit. The integers 2, -3 and 3 are exact.
"""
import csv
import json

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

# The two bound states split at order h⁴.
series = {"gap": result["gap"], "bound_gap": min(result["pairs"], key=lambda energy: energy[4])}

for row in reference:
    calculated = series[row["observable"]][int(row["power"])]
    residual = calculated - float(row["source"])
    row.update(actual=calculated, residual=residual,
               status="match" if abs(residual) <= float(row["tolerance"]) else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
