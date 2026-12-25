"""Compare with Hellmund and Janke, Phys. Rev. E 74, 051113 (2006), Eq. (12).

The equation gives the critical coupling v_c for any q as a series in 1/σ, σ = 2D - 1, with
    v = (exp(βJ) - 1)/(exp(βJ) - 1 + q).
reference.csv has its coefficients at q = 2 ("hyper2") and q = 3 ("hyper3"). They follow in three
steps from the series of χ in D = 1, 2, ... dimensions.
    1. Write 1/χ as a series in v.
    2. The coefficient of vʳ is a polynomial b_r(σ). Its values at D = 0, 1, 2, ... determine it.
    3. Solve 1/χ = 0 for v in powers of 1/σ.
"""
import csv
import json
from fractions import Fraction

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

def in_v(series, beta):
    """Insert β(v) = beta[1] v + beta[2] v² + ... into c0 + β(c1 + β(c2 + ...)), from the inside out."""
    result = [0]*len(series)
    for c in reversed(series):
        times_beta = [sum(beta[k]*result[r-k] for k in range(1, r + 1)) for r in range(len(series))]
        result = [Fraction(c) + times_beta[0], *times_beta[1:]]
    return result

def inverse(series):
    """1/series, for a series that starts with 1."""
    result = [Fraction(1)]
    for r in range(1, len(series)):
        result.append(-sum(series[k]*result[r-k] for k in range(1, r + 1)))
    return result

def interpolate(points):
    """Coefficients of the polynomial through the points (x, y), by Lagrange's formula."""
    polynomial = [0]*len(points)
    for x, y in points:
        term = [Fraction(y)]
        for other, _ in points:
            if other != x:  # multiply by (X - other)/(x - other)
                term = [(p - other*t)/(x - other) for p, t in zip([0] + term, term + [0])]
        polynomial = [p + t for p, t in zip(polynomial, term)]
    return polynomial

values = {}
for q in (2, 3):
    # Step 1. βJ = ln[1 + (q-1)v] - ln(1 - v). The Ising model of the q = 2 runs has β = βJ/2.
    # Its χ starts with 1, as in Eq. (4). The response of P_0 at q = 3 starts with 2/9.
    betaJ = [0] + [Fraction(1 - (1 - q)**k, k) for k in range(1, 20)]
    beta = [b/2 for b in betaJ] if q == 2 else betaJ
    inverse_chi = []
    for series in result[f"q={q}"]:
        chi = in_v(series, beta)
        inverse_chi.append(inverse([c * (1 if q == 2 else Fraction(9, 2)) for c in chi]))

    # Step 2. For D = 0, a free spin with χ = 1, every b_r is zero. The degree of b_r is r/2 or less, and
    # one for r = 1: in 1/χ only graphs without a cut vertex count, and apart from a single bond they
    # take two or more steps along every axis they use. The higher coefficients must vanish.
    dimensions = len(inverse_chi)
    b, excess = {}, []
    for r in range(1, 2*dimensions - 1):
        points = [(-1, 0)] + [(2*D - 1, series[r]) for D, series in enumerate(inverse_chi, 1)]
        polynomial = interpolate(points)
        degree = max(1, r//2)
        b[r] = polynomial[:degree + 1]
        excess += polynomial[degree + 1:]
    print(f"q = {q}: largest coefficient that must vanish {float(max(map(abs, excess))):.0e}")

    # Step 3. Put x = 1/σ and v = x f(x). As b_1 = -(σ + 1), the equation 1 + Σ_r b_r(σ) vʳ = 0 reads
    #     f = 1 - x f + Σ_r>1 Σ_j b_rj x^(r-j) fʳ.
    # The last sum starts at x or higher, so every pass fixes one more power of x.
    f = [Fraction(1)] + [0]*(dimensions - 1)
    for _ in range(dimensions):
        new = [Fraction(1)] + [-c for c in f[:-1]]
        power = f  # fʳ
        for r in range(2, len(b) + 1):
            power = [sum(f[i]*power[k-i] for i in range(k + 1)) for k in range(dimensions)]
            for j, b_rj in enumerate(b[r]):
                for k in range(r - j, dimensions):
                    new[k] += b_rj*power[k-r+j]
        f = new
    for k, c in enumerate(f):
        values[f"hyper{q}", k + 1] = c if q == 2 else float(c)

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
