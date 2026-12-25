"""Compare with Gerber, J. Phys. A 8, 1788 (1975), Tables 1 and 2 and Eq. (1.17).

The tables list the coefficients B_l{k₁, k₂, ...} of the free energy, Eqs. (1.5) to (1.7),
    -βF/N = Σ_l b_l Kˡ,  b_l = Σ B_l{k₁, k₂, ...} u_k₁ u_k₂ ...,  u_k = g_xᵏ + g_yᵏ + g_zᵏ,
where each sum k₁ + k₂ + ... = l. Each choice of g tests one combination of the B_l.
reference.csv has the values b_l that follow from the tables, where a bar over the last digits
means that they repeat. Values with a tolerance are rounded two digits beyond it. The model
"anifcc3" is the fcc lattice with choice 3 of g in reproduce.py, counting from 0. At each order
only choices that give independent combinations are listed.

Eq. (1.17) gives the susceptibility, divided by its value for free spins, through third order
in K̄ = K/3. Along the axis α it is
    χ_α = 3 Σ_j <s_0^α s_j^α>,
in terms of r_p = g_αᵖ, f₂ = 3/5 and the lattice constants of Domb. With z neighbours and
p₃ triangles per site (8 for fcc, otherwise 0) these are
    p₁.₁ = z/2,  p₂.₁ = z(z-1)/2,  p₃.₂ = z(z-1)²/2 - 3p₃.
"""
import csv
import json
from fractions import Fraction

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

for row in reference:
    lattice, choice = row["model"][3:-1], int(row["model"][-1])
    n = int(row["power"])
    if row["observable"] == "pressure":
        calculated = Fraction(result[lattice]["log Z"][choice][n])
    else:
        # The coefficient of Kⁿ = 3ⁿ K̄ⁿ in Tχ, with the factor 3 in the definition above.
        axis = row["observable"][-1]
        calculated = 3**(n+1) * Fraction(result[lattice]["T chi"][axis][n])
    residual = calculated - Fraction(row["source"])
    row.update(actual=calculated, residual=residual,
               status="match" if abs(residual) <= Fraction(row["tolerance"]) else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
