"""Compare with Mo and Ferer, Phys. Rev. B 43, 10890 (1991), Eq. (A1) and Tables I-III.

The appendix expands the inverse of χ(q) = Σ_r <σ_0 σ_r> exp(iq·r), with q along the axis and
planes one unit apart, in x = 2(1 - cos q) (the paper's Q²),
    1/χ(q) = Σ_n A_n(K,Δ) xⁿ,  A_n = Σ_ij α_nij Δʲ Kⁱ.                (A1)
Tables I-III follow the line Δ(K) on which A_1 = 0. They give χ(0) = 1/A_0, A_2 χ(0) and the
specific heat. The paper does not define the last. Here it is K² ∂²(ln Z)/∂K² per site at
fixed Δ. Table III is about twice as large, and no factor is applied.

Six printed K³ terms in (A1) are wrong and show as mismatches. They have the denominator 15,
which tanh K = K - K³/3 + ... cannot give at this order. The error in A_1 also shifts the
printed line Δ(K) from K² on, and with it the later terms of all three tables.
"""
import csv
import json
from fractions import Fraction
from math import factorial, prod

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

def fit(values):
    """Coefficients of the polynomial in Δ with the given values at Δ = 0, 1, 2, ..."""
    total = [Fraction(0)]*len(values)
    for d, value in enumerate(values):
        term = [Fraction(value)]
        for e in range(len(values)):
            if e != d:  # Multiply by (Δ-e)/(d-e).
                term = [(low - e*high)/(d-e) for low, high in zip([0] + term, term + [0])]
        total = [x + y for x, y in zip(total, term)]
    return total

# χ(q) = Σ_h C_h cos(hq), where C_h is the sum of the correlations over plane h, and
# cos(hq) = 1 - h² x/2! + h²(h²-1) x²/4! - h²(h²-1)(h²-4) x³/6! + ...
inverse = []  # 1/χ for each Δ, as inverse[Δ][power of K][power of x]
for planes in result["planes"]:
    chi = [[(-1)**p * sum(Fraction(C[i]) * prod(h*h - k*k for k in range(p)) for h, C in planes)
            / factorial(2*p) for p in range(4)] for i in range(7)]
    A = [[1, 0, 0, 0]]
    for i in range(1, 7):
        A.append([-sum(chi[k][r] * A[i-k][p-r] for k in range(1, i+1) for r in range(p+1))
                  for p in range(4)])
    inverse.append(A)
alpha = [[fit([A[i][n] for A in inverse[:i+1]]) for i in range(7)] for n in range(4)]

def times(a, b):
    """Product of two power series in K."""
    return [sum(a[j]*b[n-j] for j in range(n+1)) for n in range(min(len(a), len(b)))]

def on_line(terms, line):
    """Σ_ij terms[i][j] Δʲ Kⁱ as a series in K, with Δ = Δ(K)."""
    total, power = [0]*8, [1] + [0]*7  # power is Δ(K)ʲ
    for j in range(len(terms)):
        for i in range(j, len(terms)):
            for n in range(i, 8):
                total[n] += terms[i][j] * power[n-i]
        power = times(power, line)
    return total

# Solve A_1 = 0 order by order. A_1 = (3 - 12Δ) K + ..., so Δ(K) starts with 1/4 and
# the coefficient of Kⁿ in Δ(K) enters that of Kⁿ⁺¹ in A_1 with the factor -12.
line = [Fraction(1, 4)] + [Fraction(0)]*7
for n in range(1, 6):
    line[n] = on_line(alpha[1], line)[n+1] / 12

A_0 = on_line(alpha[0], line)
chi = [Fraction(1)]
for n in range(1, 7):
    chi.append(-sum(A_0[k]*chi[n-k] for k in range(1, n+1)))
log_Z = [fit([run[i] for run in result["ln Z"][:i+1]]) for i in range(8)]
heat = on_line([[i*(i-1)*c for c in row] for i, row in enumerate(log_Z)], line)

series = {"m203linechi": chi, "m203linemoment": times(on_line(alpha[2], line), chi),
          "m203m113": heat}
# The other models in reference.csv are columns of fixed n and j in α_nij. The power is i.
for number, (n, j) in {0: (0, 0), 1: (0, 1), 2: (0, 2), 3: (0, 3), 4: (0, 4), 5: (0, 5), 6: (0, 6),
                       13: (1, 0), 14: (1, 1), 16: (1, 2), 15: (1, 3), 18: (1, 4), 17: (1, 5),
                       26: (2, 1), 27: (2, 2), 28: (2, 3), 30: (2, 4), 29: (2, 5),
                       39: (3, 3)}.items():
    series[f"m203m{number}"] = {i: alpha[n][i][j] for i in range(j, 7)}

for row in reference:
    calculated = series[row["model"]][int(row["power"])]
    residual = calculated - Fraction(row["source"])
    row.update(actual=calculated, residual=residual,
               status="match" if abs(residual) <= Fraction(row["tolerance"]) else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
