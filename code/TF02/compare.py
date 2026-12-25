"""Compare with He, Hamer and Oitmaa, J. Phys. A 23, 1775 (1990), Table 1.

Coefficients of xⁿ in
  energy  the ground-state energy per site E₀/N
  gap     the mass gap F
  chi     the susceptibility χ = -(1/N) ∂²E₀/∂h² at h = 0
on the square (pauli_square) and triangular (pauli_tri) lattices.
"""
import csv
import json

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

for row in reference:
    lattice = row["model"].split("_")[1]
    calculated = result[lattice][row["observable"]][int(row["power"])]
    if row["observable"] == "energy" and row["power"] == "0":
        calculated += 1  # the constant in H
    residual = calculated - float(row["source"])
    row.update(actual=calculated, residual=residual,
               status="match" if abs(residual) <= float(row["tolerance"]) else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
