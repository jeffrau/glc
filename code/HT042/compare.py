"""Compare with Schmidt, Schnack and Luban, Phys. Rev. B 64, 224415 (2001).

Eqs. (22), (26) and (28) give χ̂ = c_1 β + c_2 β² + c_3 β³ + ... for N spins s with r = s(s+1),
    c_1 = N r/3,   c_2 = -(2/9) r² Σ_{μ<ν} J_μν,
    c_3 = (2/27) r³ Σ (J J' over pairs of bonds that share a spin) - (1/18) r² Σ_{μ<ν} J_μν².
reference.csv has c_n/N for the exchanges of the three molecules, in units of Kⁿ⁻¹.
"""
import csv
import json

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

for row in reference:
    calculated = result[row["model"]][int(row["power"])]
    residual = calculated - float(row["source"])
    row.update(actual=calculated, residual=residual,
               status="match" if abs(residual) <= float(row["tolerance"]) else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
