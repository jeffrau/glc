"""Compare with Morita, J. Phys. Soc. Japan 39, 1217 (1975), Table I.

By Eqs. (2.6), (2.7) and (2.9) the uniform longitudinal susceptibility per spin is
    χ = Σ_m I^(m) βᵐ/m!,    I^(m) = Σ_l I_l^(m) J∥ˡ J⊥ᵐ⁻ˡ⁻¹,
where I_l^(m) stands for the paper's I_∥l^(0,m)(0), at zero time and zero wave vector. The table
lists 2ᵐ⁻¹ I_l^(m). In reference.csv this is "parallel" followed by l, and "sum" is the column for
the isotropic model, J∥ = J⊥ = 1. The power is m. reference.csv leaves out the cells with l ≥ m or
with odd m - l - 1, a power of J⊥ that cannot occur. All of them are printed as zero.
"""
import csv
import json
from fractions import Fraction
from math import factorial

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

def polynomial_through(x, y):
    """Exact coefficients, lowest first, of the polynomial through the points (x, y)."""
    total = [Fraction(0)]*len(x)
    for xi, yi in zip(x, y):
        term = [yi]  # y_i Π_j (x - x_j)/(x_i - x_j)
        for xj in x:
            if xj != xi:
                term = [(a - xj*b)/(xi - xj) for a, b in zip([0] + term, term + [0])]
        total = [a + b for a, b in zip(total, term)]
    return total

table = {}
for lattice, series in result.items():  # the susceptibility for each J⊥ at J∥ = 1
    for m in range(1, 8):
        I = {int(J_perp): 2**(m-1) * factorial(m) * Fraction(chi[m])
             for J_perp, chi in series.items()}
        table[lattice, "sum", m] = I[1]
        powers = polynomial_through([J**2 for J in I], list(I.values()))  # of J⊥²
        for k in range((m-1)//2 + 1):
            table[lattice, f"parallel{m-1-2*k}", m] = powers[k]

for row in reference:
    calculated = table[row["model"], row["observable"], int(row["power"])]
    residual = calculated - Fraction(row["source"])
    row.update(actual=calculated, residual=residual,
               status="match" if residual == 0 else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
