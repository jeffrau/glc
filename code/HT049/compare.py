"""Compare with Dekeyser et al., Physica A 95, 339 (1979), Table I.

The table lists the coefficients a_n of (1/N) ln Z = Σ a_n Kⁿ for eight values of S.
GLC used H = -Σ (Sˣ_i Sˣ_j + Sʸ_i Sʸ_j). By Eq. (1) of the paper β = 2K/(S(S+1)), so
    a_n = [2/(S(S+1))]ⁿ × (coefficient of βⁿ).
"""
import csv
import json

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

for row in reference:
    n = int(row["power"])
    S = int(row["model"].removeprefix("fcc_xy_"))/2  # The label is 2S.
    calculated = (2/(S*(S+1)))**n * result[row["model"]][n]

    residual = calculated - float(row["source"])
    row.update(actual=calculated, residual=residual,
               status="match" if abs(residual) <= float(row["tolerance"]) else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
