"""Compare with Hamer and Guttmann, J. Phys. A 22, 3653 (1989), Tables 1 to 3.

Coefficients of xⁿ in
  E    the ground-state energy per site ω₀/N
  gap  the mass gap F = ω₁ - ω₀
  chi  the susceptibility χ = -(1/N) ∂²ω₀/∂h² at h = 0
for the Ising model on the square and triangular lattices, and for the O(2) and O(3) rotors
on the line, square and triangular lattices (2_line, 3_line, ...).
"""
import csv
import json
from fractions import Fraction

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

for row in reference:
    model, observable, n = row["model"], row["observable"], int(row["power"])
    calculated = Fraction(result[model][observable][n])
    if model in ("square", "tri") and observable == "E" and n == 0:
        calculated += 1  # the constant in the Ising Hamiltonian
    residual = calculated - Fraction(row["source"])
    row.update(actual=float(calculated), residual=float(residual),
               status="match" if abs(residual) <= Fraction(row["tolerance"]) else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
