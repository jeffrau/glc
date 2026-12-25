"""Compare with Oitmaa, Hamer and Zheng, J. Phys. A 24, 2863 (1991), Table 1.

Coefficients of xⁿ, with x = λ², in
  E    the ground-state energy per site E₀/N
  M    the magnetization (1/N) ∂E₀/∂h at h = 0, which is <Sᶻ>
  chi  the susceptibility -(1/N) ∂²E₀/∂h² at h = 0
  gap  the mass gap m
"""
import csv
import json
from fractions import Fraction

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

neighbours = {"square": 4, "tri": 6, "honey": 3}

for row in reference:
    lattice, observable, n = row["model"], row["observable"], int(row["power"])
    series = result[lattice][observable]
    if observable == "gap":
        # The honeycomb lattice has two excitations at zero momentum. They split at order λ²,
        # and the gap is the lower one.
        series = min(series, key=lambda band: band[2])
    calculated = series[2*n]
    if observable == "E" and n == 0:
        calculated += neighbours[lattice]/2 / 4  # the constant ¼ per bond in H
    residual = calculated - float(Fraction(row["source"]))
    row.update(actual=calculated, residual=residual,
               status="match" if abs(residual) <= float(row["tolerance"]) else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
