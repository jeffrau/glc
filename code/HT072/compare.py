"""Compare with Bhattacharyya, De, Gazit and Auerbach, Phys. Rev. B 109, 035117 (2024).

For density n and boson charge q = 1, Appendix A expands the magnetization m = 2n - 1 and the
conductivity sum rule χ = (1/A) Im<[Pˣ, jˣ]> = t <S⁺_i S⁻_j + h.c.>, with i and j neighbours
along x. There are two bonds per site, so with log Z per site and u = βμ
    m = 2 ∂(log Z)/∂u,    χ = (t/2β) ∂(log Z)/∂t.
The results are polynomials in m, or in δ = tanh(u/2), the magnetization at β = 0:
    m = δ + (βt)² × A4(δ),    χ = βt² × A7 + β³t⁴ × (A8(δ) at fixed μ, or A9(m) at fixed density).
Eq. (7) gives the same χ in terms of n. Its β³t⁴ term is compared at half filling, n = 1/2.
There it is a quarter of A9, because Eq. (7) has an extra factor (1 - n)².
"""
import csv
import json
from fractions import Fraction

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

def polynomial_through(x, y):
    """Exact coefficients, lowest first, of the polynomial through the points (x, y)."""
    total = [Fraction(0)]*len(x)
    for xi, yi in zip(x, y):
        term = [yi]  # y_i Π_j (x - x_j)/(x_i - x_j)
        for xj in x:
            if xj != xi:
                term = [(a - xj*b)/(xi - xj) for a, b in zip([0] + term, term + [0])]
        total = [a + b for a, b in zip(total, term)]
    return total

# c[n][k] is the coefficient of βⁿ t²ᵏ μⁿ⁻²ᵏ, which is (βt)²ᵏ uⁿ⁻²ᵏ, in log Z.
c = {n: polynomial_through([int(t)**2 for t in result],
                           [Fraction(series[n]) for series in result.values()])
     for n in (2, 4, 6, 8)}

# log Z = ... + (βt)² f(δ) + (βt)⁴ g(δ) + ... The two hops in f join two sites and the four hops
# in g join at most four, so f stops at δ² and g at δ⁴. Use u² = 4δ² + 8δ⁴/3 + ... .
f0, f2 = c[2][1], 4*c[4][1]
g0, g2, g4 = c[4][2], 4*c[6][2], 16*c[8][2] + Fraction(8, 3)*c[6][2]

# m = δ + 2(βt)² df/du, with dδ/du = (1 - δ²)/2 and df/dδ = 2 f2 δ.
A4 = {1: 2*f2, 3: -2*f2}
A7 = {0: f0, 2: f2}
A8 = {0: 2*g0, 2: 2*g2, 4: 2*g4}
# At fixed density δ = m - (βt)² A4(m). In A7 this adds -(dA7/dδ) A4 = -2 f2 m A4(m) to A8.
A9 = {0: A8[0], 2: A8[2] - 2*f2*A4[1], 4: A8[4] - 2*f2*A4[3]}

calculated = {"A4_delta": A4, "A7_m": A7, "A8_delta": A8, "A9_m": A9,
              "eq7_half_filling_beta": {3: A9[0]}}  # power of β, at m = 0

for row in reference:
    value = calculated[row["observable"]][int(row["power"])]
    residual = value - Fraction(row["source"])
    row.update(actual=value, residual=residual,
               status="match" if residual == 0 else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
