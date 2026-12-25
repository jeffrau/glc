"""Compare with Hermele, Fisher and Balents, Phys. Rev. B 69, 064404 (2004), Eq. (6).

The effective Hamiltonian in the ice states, with N_t tetrahedra, is
    H_eff = (J⊥²/Jz)(J⊥/Jz - 1) N_t + J_ring Σ_hexagons (S₁⁺S₂⁻S₃⁺S₄⁻S₅⁺S₆⁻ + h.c.),
    J_ring = 3J⊥³/(2Jz²).

  shift_per_tetrahedron  the constant term, from the energy without a field. The cell has 6
                         tetrahedra.
  abs_Jring              the size of J_ring. Flipping a hexagon reverses six spins and costs 6h in
                         the field h. In second-order perturbation theory in J_ring each flippable
                         hexagon lowers the energy by J_ring²/(6h). There are two per cell, so
                         E₆ = -2 J_ring²/(6h) + O(1) at order J⊥⁶. This does not give the sign.
"""
import csv
import json
from fractions import Fraction
from math import sqrt

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

h = Fraction(1, 10**14)  # as in reproduce.py. The O(1) part of E₆ changes J_ring by about 10⁻¹².
E6 = Fraction(result["field"][6])

for row in reference:
    if row["observable"] == "shift_per_tetrahedron":
        calculated = float(Fraction(result["no field"][int(row["power"])]) / 6)
    else:
        calculated = sqrt(-6*h*E6 / 2)
    residual = calculated - float(Fraction(row["source"]))
    row.update(actual=calculated, residual=residual,
               status="match" if abs(residual) <= float(row["tolerance"]) else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
