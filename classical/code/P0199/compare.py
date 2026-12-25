"""Compare with Bogolyubov and others, Theor. Math. Phys. 26, 230 (1976), Table 1.

The table lists the coefficients c_nk in Eq. (12), the Legendre transform of w = ln Z,
    φ(α, x) = w - αa = φ_0(α) + Σ_nk c_nk xⁿ α²ᵏ,
at fixed magnetization α = ∂w/∂a. The models m110m0 to m110m8 are k = 0 to 8 for cub 1.
Nine each follow for bcc 1, fcc 1 and cub 2.

At α = 1 all spins are aligned and w = a + qx/2, with q neighbours per site. The coefficients
of every order n > 1 therefore add up to zero. This gives c_84 of cub 2 the minus sign in
reference.csv, which is not visible in the available copy of the table.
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

def times(a, b, order):
    """Product of two series {(i, j): coefficient of xⁱ aʲ}, up to the total power order."""
    c = defaultdict(Fraction)
    for (i, j), u in a.items():
        for (k, l), v in b.items():
            if i + j + k + l <= order:
                c[i+k, j+l] += u*v
    return c

lattices = ["cub 1", "bcc 1", "fcc 1", "cub 2"]
c = {}  # c[lattice, n, k]
for lattice in lattices:
    w = {(i, int(j)): Fraction(value)/factorial(int(j))
         for j, series in result[lattice].items() for i, value in enumerate(series)}
    order = max(i for i, j in w) - 2

    # a/α = 1/(1 - d) = 1 + d + d² + ..., where d = 1 - α/a and α = ∂w/∂a.
    d = {(i, j-2): -j*value for (i, j), value in w.items() if j > 0 and (i, j) != (0, 2)}
    a_over_alpha = {(0, 0): Fraction(1)}
    for _ in range(order):
        a_over_alpha = times(d, a_over_alpha, order)
        a_over_alpha[0, 0] += 1

    # Since ∂φ/∂α = -a, Lagrange's inversion formula makes the coefficient of αᵐ in φ equal to
    # -1/(m(m-1)) times the coefficient of aᵐ⁻² in (a/α)ᵐ⁻¹.
    for n in range(1, 9):
        c[lattice, n, 0] = w[n, 0]
    power = a_over_alpha
    for m in range(2, 18, 2):
        for n in range(1, 9):
            if n + m <= order + 2:
                c[lattice, n, m//2] = -power[n, m-2] / (m*(m-1))
        power = times(times(power, a_over_alpha, order), a_over_alpha, order)

for row in reference:
    table_column, k = divmod(int(row["model"].removeprefix("m110m")), 9)
    calculated = c[lattices[table_column], int(row["power"]), k]
    residual = calculated - Fraction(row["source"])
    row.update(actual=calculated, residual=residual,
               status="match" if abs(residual) <= Fraction(row["tolerance"]) else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
