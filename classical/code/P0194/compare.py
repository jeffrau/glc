"""Compare with Gaunt and Baker, Phys. Rev. B 1, 1184 (1970), Appendix.

With v = tanh(J/kT), τ = tanh(mH/kT) and M the magnetization per site in units of m, Eq. (2.4) is
    τ = M Σ_n ψ_n(M) vⁿ,  ψ_0 = 1.
The appendix lists the polynomials ψ_n(M), of degree n in M². In reference.csv the names
"m068m0", "m068m1", ... stand for the terms M⁰, M², ... on the lattices sq, t, d, sc, bcc, fcc in turn.
"""
import csv
import json
from collections import defaultdict
from fractions import Fraction
from math import factorial

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

# K = atanh v = v + v³/3 + v⁵/5 + ..., so Kᵐ = Σ_n power[m][n] vⁿ. The same holds for h and τ.
size = 25
atanh = [Fraction(n % 2, max(n, 1)) for n in range(size)]
power = [[Fraction(n == 0) for n in range(size)]]
for m in range(1, size):
    power.append([sum(power[-1][j]*atanh[n-j] for j in range(n+1)) for n in range(size)])

def times(a, b, degree):
    """Product of two double series, {(i, j): coefficient of vⁱ τʲ}, through a total degree."""
    c = defaultdict(Fraction)
    for (i, j), x in a.items():
        for (k, l), y in b.items():
            if i + j + k + l <= degree:
                c[i+k, j+l] += x*y
    return c

first_name = {"sq": 0, "t": 16, "d": 27, "sc": 44, "bcc": 57, "fcc": 70}
series = {}
for name, derivatives in result.items():
    degree = len(derivatives["2"]) - 1  # highest total power of v and τ in M/τ

    # M = ∂(ln Z)/∂h in powers of K and h.
    M_Kh = {(n, int(j)-1): Fraction(c)/factorial(int(j)-1)
            for j, column in derivatives.items() for n, c in enumerate(column)}

    # M/τ in powers of v and τ.
    ratio = {}
    for n in range(degree + 1):
        for j in range(0, degree + 1 - n, 2):
            ratio[n, j] = sum(c * power[a][n] * power[b][j+1] for (a, b), c in M_Kh.items()
                              if a <= n and b <= j+1)

    # R = τ/M.
    R = {}
    for n, j in ratio:
        R[n, j] = int(n == j == 0) - sum(c * R[n-a, j-b] for (a, b), c in ratio.items()
                                         if (a, b) != (0, 0) and a <= n and b <= j)

    # Lagrange's formula inverts M = τ/R(τ). The coefficient of Mʲ⁺¹ in τ is
    # that of τʲ in Rʲ⁺¹, divided by j+1.
    R2, power_of_R = times(R, R, degree), R
    for j in range(0, degree + 1, 2):
        for n in range(degree + 1 - j):
            series[f"m068m{first_name[name] + j//2}", n] = power_of_R[n, j] / (j+1)
        power_of_R = times(power_of_R, R2, degree)

for row in reference:
    calculated = series[row["model"], int(row["power"])]
    residual = calculated - Fraction(row["source"])
    row.update(actual=calculated, residual=residual,
               status="match" if residual == 0 else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
