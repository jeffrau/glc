"""Compare with Schmidt and Uhrig, cond-mat/0211627, Tables I and II.

The tables analyse the relative weights I_n,rel = 4 I_n with Padé approximants [m,n] to
logarithmic derivatives in λ: Table I for I_1,rel, and Table II for the derivative of I_2,rel.
In I_15 and II_14 the digits are m and n.
  pole             position λ0 of the singularity
  residue          exponent γ at λ0, from (λ0 - λ)^γ
  biased_exponent  γ when the singularity is put at λ = 1
  integral         I_2,rel at λ = 1, with ∂I_2,rel ∝ (1 - λ)^(-2/3) near λ = 1
The paper does not say if m or n is the degree of the numerator. With m the biased exponents
[4,2] and [2,4] of Table I agree. With n they would be exchanged.

Three entries of Table I are left out. [2,4] has no positive real pole, and the pole and exponent
printed for it repeat those of [1,5]. [0,6] does not exist, because I_1,rel has no term linear in
λ and its logarithmic derivative therefore starts at order λ.
"""
import csv
import json
from fractions import Fraction
import numpy as np
import glc

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

# GLC averages over the two spins of a dimer, of which one is probed. That gives a factor of 2,
# and I_n,rel = 4 I_n.
I1 = 8*np.mean(result["one"], axis=0)
I2 = 8*np.mean(result["two"], axis=0)
# States with three triplons enter at λ⁴, so through λ³ the sum rule is I_1,rel + I_2,rel = 1.
print("largest violation of the sum rule:", abs((I1 + I2[:8] - [1, 0, 0, 0, 0, 0, 0, 0])[:4]).max())
# The amplitude to create two triplons starts at order 1, so I_2 starts at λ² and is known
# through λ⁸. Its derivative is λ times a series that starts with a constant.
dI2_over_x = np.arange(2, 9)*I2[2:]

log_derivative = {"I": glc.Series(I1).logarithm().derivative(),
                  "II": glc.Series(dI2_over_x).logarithm().derivative()}

def integrate(fit):
    """I_2,rel at λ = 1, when the derivative of ln(∂I_2,rel) is 1/λ + (2/3)/(1-λ) + fit(λ)."""
    u = np.linspace(1, 0, 20001)
    x = 1 - u**3  # then (1-λ)^(-2/3) dλ is -3 du, which has no singularity
    f = np.array([fit.evaluate(t) for t in x])
    exponent = np.append(0, np.cumsum((f[1:] + f[:-1])/2 * np.diff(x)))
    return np.trapezoid(dI2_over_x[0]*x*np.exp(exponent) * -3, u)

for row in reference:
    table, (m, n) = row["model"].split("_")
    m, n = int(m), int(n)
    series = log_derivative[table]
    quantity = row["observable"]
    if quantity in ("pole", "residue"):
        fit = series.pade(m, n)
        pole = min(p.real for p in fit.poles if abs(p.imag) < 1e-10 and p.real > 0)
        calculated = pole if quantity == "pole" else glc.pade_residue(fit, pole).real
    elif quantity == "biased_exponent":
        # Near λ = 1 the logarithmic derivative is γ/(λ - 1).
        calculated = (series*glc.Series([-1, 1] + [0]*(series.order - 1))).pade(m, n).evaluate(1)
    else:
        # Take out the prescribed singularity, (2/3)/(1-λ) = 2/3 (1 + λ + λ² + ...).
        calculated = integrate(glc.pade([c - 2/3 for c in series.coefficients], m, n))

    residual = calculated - float(Fraction(row["source"]))
    row.update(actual=calculated, residual=residual,
               status="match" if abs(residual) <= float(row["tolerance"]) else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
