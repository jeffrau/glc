"""Compare with Gelfand, Zheng, Hamer and Oitmaa, cond-mat/9705201, Table I and Eqs. (A1)-(A3).

dimer_bilayer_2, 4, 6 and 8 are S = 1, 2, 3 and 4 in Table I. It lists the coefficients of λⁿ
in the gap Δ/J2 and in J2 χ.

bilayer_polynomial is the appendix, for any S. Each coefficient of λⁿ is a polynomial in
R = S(S+1), and "gap R^m" is the term in Rᵐ:
    (A1) energy per site over J2,   (A2) Δ/J2,   (A3) J2 χ divided by 4R/3.

In (A2) the term λ⁶R is printed as 0.112022751, and GLC gives 0.1202273. The paper's other
terms at λ⁶ and its Table I for S = 1 require 0.1202276, so the printed number seems to have
a digit 1 too many.

Most other terms at λ⁵ and above differ by more than the last printed digit. They nearly cancel
at integer spin, where the printed polynomials give Table I to about ten digits. They are
probably rounding errors of the paper's own fit.
"""
import csv
import json
from fractions import Fraction

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

def polynomial(points):
    """Coefficients of the polynomial through the points (R, value), by Lagrange's formula.
    Rounding errors would grow too much here in floating point, so R and the values are fractions."""
    total = [0]*len(points)
    for R, value in points:
        term = [value]
        for other, _ in points:
            if other != R:  # Multiply by (x - other)/(R - other).
                term = [(a - other*b)/(R - other) for a, b in zip([0] + term, term + [0])]
        total = [a + b for a, b in zip(total, term)]
    return total

def appendix(quantity, n):
    """Coefficients of 1, R, R², ... at order λⁿ. The highest power is Rⁿ."""
    # Lowest power of R: the energy starts at R² and the others at R, except at order zero.
    lowest = {"energy": 2 if n else 1, "gap": 1 if n else 0, "chi": 1 if n else 0}[quantity]
    points = []
    for twice_S in range(1, max(n + 1 - lowest, 1) + 1):  # as many spins as unknown terms
        R = Fraction(twice_S*(twice_S + 2), 4)
        value = Fraction(result[f"dimer_bilayer_{twice_S}"][quantity][n])
        if quantity == "chi":
            value /= 4*R/3
        points.append((R, value / R**lowest))
    return [0]*lowest + polynomial(points)

for row in reference:
    n = int(row["power"])
    if row["model"] == "bilayer_polynomial":
        quantity, m = row["observable"].split(" R^")
        calculated = float(appendix(quantity, n)[int(m)])
    else:
        calculated = result[row["model"]][row["observable"]][n]
    residual = calculated - float(row["source"])
    row.update(actual=calculated, residual=residual,
               status="match" if abs(residual) <= float(row["tolerance"]) else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
