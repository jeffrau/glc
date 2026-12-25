"""Compare with Knetter and Uhrig, cond-mat/9906243, Eq. (44) and Appendix C.

"α^m" is the coefficient of αᵐ in the energy per spin ε0/J, Eq. (44), without the
prefactor (1 - 2α)². The constant -3/8 of the dimers is not part of Eq. (44).

"cos j ᾱ^m" is the coefficient of ᾱᵐ in a_j of Appendix C, with ᾱ = 1 - 2α.
For j = 0 this is a_0 - E_0, the energy of a triplet that does not move.
The paper expands in λ/4. The reference values are coefficients of λⁿ.

Eq. (39b) writes the dispersion as a_0 - E_0 + Σ_j 2 a_j cos(jk), with a_j the hopping
amplitude of Eq. (38). Appendix C gives a_1 = -ᾱλ/2 at first order, but the amplitude is
-ᾱλ/4. So for j > 0 the printed a_j must be the coefficients of cos(jk), which are twice
the amplitudes.
"""
import csv
import json
import numpy as np

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv", encoding="utf-8") as f:
    reference = list(csv.DictReader(f))

def polynomial(x, y, degree):
    return np.polynomial.Polynomial.fit(x, y, degree).convert().coef

for row in reference:
    quantity, power = row["observable"].split("^")
    n = int(row["power"])
    if quantity == "α":
        x = [alpha for alpha, _ in result["energy"]]
        y = [energy[n] / (1 - 2*alpha)**2 for alpha, energy in result["energy"]]
        coefficients = polynomial(x, y, n - 2)
    else:
        j = int(quantity.split()[1])
        x = [1 - 2*alpha for alpha, _ in result["hopping"]]
        y = [(2 if j else 1)*hopping[j][n] for _, hopping in result["hopping"]]
        coefficients = polynomial(x, y, n)
    calculated = coefficients[int(power)]
    residual = calculated - float(row["source"])
    row.update(actual=calculated, residual=residual,
               status="match" if abs(residual) <= float(row["tolerance"]) else "mismatch")

with open("comparison.csv", "w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
