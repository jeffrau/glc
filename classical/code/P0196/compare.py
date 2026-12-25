"""Compare with Harbus and Stanley, Phys. Rev. B 8, 1141 (1973), Table I.

The table lists the coefficients of vⁿ, v = tanh(J_xy/kT), in the reduced susceptibilities
    kTχ/Nμ² = Σ a_n vⁿ (uniform),  kTχ_st/Nμ² = Σ b_n vⁿ (staggered, + and - on alternate planes),
as polynomials in X = tanh²(h), h = μH/kT. The names in reference.csv are "m087m0" to "m087m3"
for X⁰ to X³ in a_n, and "m087m10" to "m087m13" for X⁰ to X³ in b_n.
"""
import csv
import json
from fractions import Fraction
from math import factorial

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

def polynomial(points):
    """Coefficients of the polynomial through the points (x, y), by Newton's formula."""
    def at(p, x):
        return sum(c * x**k for k, c in enumerate(p))
    p, nodes = [], [Fraction(1)]
    for x, y in points:
        step = (y - at(p, x)) / at(nodes, x)
        p = [a + step*b for a, b in zip(p + [0], nodes)]
        nodes = [a - x*b for a, b in zip([0] + nodes, nodes + [0])]  # the product of (X - x) so far
    return p

# atanh v = v + v³/3 + v⁵/5 + ..., so (atanh v)ᵐ = Σ_n power[m][n] vⁿ.
size = 11
atanh = [Fraction(n % 2, max(n, 1)) for n in range(size)]
power = [[Fraction(n == 0) for n in range(size)]]
for m in range(1, size):
    power.append([sum(power[-1][j]*atanh[n-j] for j in range(n+1)) for n in range(size)])

# Coefficients of (J_xy/kT)ⁿ h²ᵏ. The uniform susceptibility is ∂²(ln Z)/∂h², so the
# derivative of ln Z of order 2k+2 gives its term h²ᵏ.
uniform = {(n, int(j)//2 - 1): Fraction(c) / factorial(int(j) - 2)
           for j, column in result["uniform"].items() for n, c in enumerate(column)}

# The staggered susceptibility is known at μH = 0, 1, ..., 5, in units of J_xy. The coefficient
# of 1/Tⁿ is a polynomial in (μH)², and its term (μH)²ᵏ belongs to (J_xy/kT)ⁿ⁻²ᵏ h²ᵏ.
staggered = {}
for n in range(size):
    points = [(field**2, Fraction(run[n])) for field, run in enumerate(result["staggered"])]
    for k, c in enumerate(polynomial(points)[:n//2 + 1]):
        staggered[n-2*k, k] = c

# Insert J_xy/kT = atanh v and h = atanh √X.
series = {}
for first_name, a in [(0, uniform), (10, staggered)]:
    for n, k in a:
        series[f"m087m{first_name + k}", n] = sum(
            a[i, j] * power[i][n] * power[2*j][2*k] for i in range(n+1) for j in range(k+1))

for row in reference:
    calculated = series[row["model"], int(row["power"])]
    residual = calculated - int(row["source"])
    row.update(actual=calculated, residual=residual,
               status="match" if residual == 0 else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
