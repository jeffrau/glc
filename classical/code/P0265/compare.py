"""Compare with Thomaz and Rojas, Condens. Matter Phys. 15, 13706 (2012), Eq. (13).

The equation gives the free energy per site W to order β² for the scaled spin s = S/√(S(S+1)),
    H = Σ_i [J sᶻ_i sᶻ_i+1 - h sᶻ_i + D (sᶻ_i)²],
so J = S(S+1) J', D = S(S+1) D' and h = √(S(S+1)) h', Eq. (4). With u = 1/[S(S+1)] it reads
    W = -ln(2S+1)/β + D/3 + β [-h²/6 - J²/18 - (2/45 - u/30) D²]
        + β² [J h²/9 + (2/45 - u/30) h² D + (4/135 - u/45) J² D + (8/2835 - 4u/315 + u²/126) D³].
This is the paper's equation with the terms in S collected.

Names in reference.csv, with n the power of β:
    term(j)(m)(d)(k)    coefficient of Jʲ h²ᵐ Dᵈ uᵏ, for example term2011 for J² D u,
    limit(j)(m)(d)      coefficient of Jʲ h²ᵐ Dᵈ for S → ∞, where u = 0, from its own calculation.
"""
import csv
import json
from fractions import Fraction

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

# Term (j, m, d) of order β^(j+2m+d-1) and the run that contains it. In a run with two couplings the
# terms of each coupling alone are subtracted. W is even in h, and even in J at h = 0, so nothing
# else is left at these orders.
terms = {(0, 0, 1): "D", (0, 0, 2): "D", (0, 0, 3): "D", (0, 1, 0): "h", (2, 0, 0): "J",
         (2, 0, 1): "JD", (0, 1, 1): "hD", (1, 1, 0): "Jh"}

values = {}
for (j, m, d), name in terms.items():
    n = j + 2*m + d - 1
    points = []  # (u, coefficient)
    for b, run in result.items():
        # W = -ln Z/β
        W = {k: -Fraction(series[n + 1]) for k, series in run.items()}
        c = W[name] - sum(W[k] for k in name if len(name) == 2)
        if b == "infinity":
            values[f"limit{j}{m}{d}", n] = c
        else:
            S = Fraction(2**int(b) - 1, 2)
            u = 1/(S*(S + 1))
            points.append((u, c * u**(j + m + d)))  # from J', h' and D' to J, h and D

    # To this order W contains <(sᶻ)²>, <(sᶻ)⁴> and <(sᶻ)⁶>, which are polynomials in u of degree 0, 1
    # and 2. Lagrange's formula through the four spins gives the coefficients, and that of u³ is zero.
    polynomial = [0]*4
    for x, y in points:
        term = [y]
        for other, _ in points:
            if other != x:  # multiply by (X - other)/(x - other)
                term = [(p - other*t)/(x - other) for p, t in zip([0] + term, term + [0])]
        polynomial = [p + t for p, t in zip(polynomial, term)]
    assert polynomial[3] == 0, "not a quadratic polynomial in u"
    for k in range(3):
        values[f"term{j}{m}{d}{k}", n] = polynomial[k]

for row in reference:
    calculated = values[row["model"], int(row["power"])]
    residual = calculated - Fraction(row["source"])
    row.update(actual=calculated, residual=residual,
               status="match" if abs(residual) <= Fraction(row["tolerance"]) else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
