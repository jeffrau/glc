"""Compare with Rogiers, Phys. Lett. A 58, 295 (1976), Eqs. (6) and (7).

Each coefficient of Kⁿ in ln Z and in Y is a polynomial in the anisotropy η. Find it from the
seven values of η in result.json.
Y = (1/N) Σ_ij <S⁺_i S⁻_j + S⁻_i S⁺_j> is the variance of Σ 2Sˣ per spin, and is 1 at K = 0 as in
Eq. (7). Eq. (5) has the prefactor 2/N, which would give 2.

The one mismatch is the term in η²K⁵ of ln Z, printed as +11/2. GLC gives -11/2.
"""
import csv
import json
from fractions import Fraction

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

etas = [Fraction(run["eta"]) for run in result]

def interpolate(values):
    """Coefficients of the polynomial in η through these values, by Lagrange's formula.
    Y is in floating point, but at these η its coefficients are short decimals. Read as
    decimals they are exact, and then so is the interpolation."""
    total = [0]*len(etas)
    for eta_k, value in zip(etas, values):
        term = [Fraction(str(value))]
        for eta in etas:
            if eta != eta_k:  # Multiply by (η - eta)/(eta_k - eta).
                term = [(a - eta*b)/(eta_k - eta) for a, b in zip([0]+term, term+[0])]
        total = [a + b for a, b in zip(total, term)]
    return total

quantity = {"logZ": "ln Z", "Y": "Y"}
for row in reference:
    n = int(row["power"])
    k = int(row["model"].removeprefix("eta^"))
    calculated = float(interpolate([run[quantity[row["observable"]]][n] for run in result])[k])

    residual = calculated - float(Fraction(row["source"]))
    row.update(actual=calculated, residual=residual,
               status="match" if abs(residual) <= float(row["tolerance"]) else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
