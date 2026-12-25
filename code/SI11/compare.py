"""Compare with Lee and Wang, Physica 108B, 1067 (1981), Tables I and II.

  A         Table I. The coefficients A_n in χ = (2/D) Σ_n A_n [J(0)/D]ⁿ.
  critical  Table II. The critical ratio D_c/J(0) = [n U_n - (n-2) U_(n-2)]/2, Eq. (5).
  gamma     Table II. The exponent γ = 1 + [U_(n-2) - U_n] / [U_n/(n-2) - U_(n-2)/n], Eq. (6).
Here U_n = A_n/A_(n-1).
"""
import csv
import json
from fractions import Fraction

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

for row in reference:
    n = int(row["power"])
    A = [c/2 for c in result[row["model"]]]  # GLC gives χ with D = J(0) = 1.
    if row["observable"] == "A":
        calculated = A[n]
    else:
        U, V = A[n]/A[n-1], A[n-2]/A[n-3]  # U_n and U_(n-2)
        if row["observable"] == "critical":
            calculated = (n*U - (n-2)*V)/2
        else:
            calculated = 1 + (V - U)/(U/(n-2) - V/n)

    residual = calculated - float(Fraction(row["source"]))
    row.update(actual=calculated, residual=residual,
               status="match" if abs(residual) <= float(row["tolerance"]) else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
