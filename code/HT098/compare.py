"""Compare with Dalton and Wood, Phys. Rev. 138, A779 (1965), Appendices I and II.

With K = J1/kT, Eqs. (8) and (9) are
    log Z = log 2 + Σ e_n Kⁿ/(2ⁿ n!),   kT χ/m² = 1 + Σ j_n Kⁿ/(2ⁿ n!),   per spin.
Appendix I gives e_n and j_n/2 as polynomials in α = J2/J1. In reference.csv e_p and j_p are
the coefficients of αᵖ in e_n and j_n.
Appendix II gives e_n and j_n for equal exchange in two shells (sc12, bcc12, fcc12) or three
(sc123, bcc123).
"""
import csv
import json
from fractions import Fraction
from math import factorial

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

def coefficient(series, name, n):
    """e_n or j_n."""
    # χ starts at 1/kT, so kT χ at order n is the coefficient n + 1.
    c = series["log Z"][n] if name == "e" else series["chi"][n+1]
    return 2**n * factorial(n) * Fraction(c)

def polynomial(points):
    """Coefficients of the polynomial through the points (x, y), lowest power first."""
    total = [0]*len(points)
    for xi, yi in points:
        term = [yi]
        for xj, _ in points:
            if xj != xi:  # Multiply by (x - xj)/(xi - xj).
                term = [(a - xj*b)/(xi - xj) for a, b in zip([0] + term, term + [0])]
        total = [t + c for t, c in zip(total, term)]
    return total

for row in reference:
    model, n = row["model"], int(row["power"])
    name, _, p = row["observable"].partition("_")
    if p:
        points = [(int(alpha), coefficient(series, name, n))
                  for alpha, series in result[model].items()]
        calculated = polynomial(points)[int(p)]
    elif model.endswith("123"):
        calculated = coefficient(result[model], name, n)
    else:
        calculated = coefficient(result[model.removesuffix("12")]["1"], name, n)

    residual = calculated - int(row["source"])
    row.update(actual=calculated, residual=residual,
               status="match" if residual == 0 else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
