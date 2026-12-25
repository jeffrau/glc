"""Compare with Rogiers and Dekeyser, Phys. Lett. A 46, 206 (1973), the series on pp. 206-207.

The paper gives (1/N) ln Z and Y = (1/N) Σ_ij <S⁺_i S⁻_j + S⁻_i S⁺_j> in powers of K = βJ, with
coefficients that are polynomials in y = exp(βH) and x = 1/(1+y). The published values here
are those expressions, as printed, expanded in K at fixed h = H/J, where βH = hK.
    ln Z:  the energy is E = -∂(ln Z)/∂K, so the coefficient of Kⁿ is -E_{n-1}/n.
    Y:     equal to the variance of Σ_i 2Sˣ_i per spin, because <Sˣ_i Sˣ_j> = <Sʸ_i Sʸ_j>.

Two misprints account for every mismatch in ln Z:
    K⁵  the term -110 (y² + y³) lacks a factor x⁵. As printed, ln Z changes when H changes sign.
    K⁸  the term -5624696 x⁶ (y² + y⁴) should have a plus sign.
The authors' later paper, Physica A 81, 72 (1975), Table I, has x⁵ in the first and a plus sign
in the second.
"""
import csv
import json
from fractions import Fraction

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

for row in reference:
    run = result[row["model"]]  # the model is labelled by h
    n = int(row["power"])
    if row["observable"] == "logZ":
        calculated = float(-Fraction(run["energy"][n-1])/n)
    else:
        calculated = run["Y"][n]

    residual = calculated - float(Fraction(row["source"]))
    row.update(actual=calculated, residual=residual,
               status="match" if abs(residual) <= float(row["tolerance"]) else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
