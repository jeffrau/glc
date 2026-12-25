"""Compare with Bogolyubov, J. Sov. Math. 23, 2379 (1983), Appendix.

The appendix lists the coefficients of the polynomials P_k in the Legendre transform of w = ln Z,
    φ(α, x) = w - αa = f(α) + Σ_k P_k(V) α²ᵏ,                                         (2), (7)
at fixed magnetization α = ∂w/∂a. Here f is φ at x = 0, V = qx, and each site has q neighbours.

The paper cuts its decimals off after seven places instead of rounding them. This alone explains
61 of the 90 values outside half a unit. The other 29 are errors in the paper.
Near full alignment only single spins are flipped, and φ - f is linear in x up to terms of
order (1 - α)². So at each order n > 1 the sum over k of the coefficients is zero, and so is the
sum of k times the coefficients.
- fcc-1, V⁹ in P_0. The sum requires 0.0000469, not 0.0000496.
- sc-2, V⁶ and V⁷. The paper is short of 60 hexagons per site. By Eqs. (3) and (4) a hexagon gives
  (1 - α²)⁶ x⁶, and 12 α² (1 - α²)⁶ x⁷ with one of its bonds used twice.
  At V⁶ the sums also require 0.0003046 in P_5, not 0.0003035.
- bcc-2, V⁸. The paper is short of 1584 (1 - α²)⁸ x⁸, the form of a ring of eight bonds.
- fcc-2, V⁷. The paper has 25056 α² (1 - α²)⁶ x⁷ too much, the form of a graph with seven bonds in
  which three paths join the same two sites.
- fcc-2 and sc-2, V⁸. The differences have the factor (1 - α²)⁶ of graphs with six or more sites.
- bcc-2, V⁵ in P_5. The sum suggests 0.0002595, not 0.0002593.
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

def times(a, b):
    """Product of two series {(i, j): coefficient of xⁱ aʲ}, up to the total power 14."""
    c = defaultdict(Fraction)
    for (i, j), u in a.items():
        for (k, l), v in b.items():
            if i + j + k + l <= 14:
                c[i+k, j+l] += u*v
    return c

q = {"fcc-1": 12, "bcc-2": 14, "fcc-2": 18, "sc-2": 18}
L = {}  # L[lattice, n, k] is the coefficient of Vⁿ α²ᵏ.
for lattice in result:
    w = {(i, int(j)): Fraction(value)/factorial(int(j))
         for j, series in result[lattice].items() for i, value in enumerate(series)}

    # a/α = 1/(1 - d) = 1 + d + d² + ..., where d = 1 - α/a and α = ∂w/∂a = a + ...
    d = {(i, j-2): -j*value for (i, j), value in w.items() if j > 0 and (i, j) != (0, 2)}
    a_over_alpha = {(0, 0): Fraction(1)}
    for _ in range(14):
        a_over_alpha = times(d, a_over_alpha)
        a_over_alpha[0, 0] += 1

    # Since ∂φ/∂α = -a, Lagrange's inversion formula makes the coefficient of αᵐ in φ equal to
    # -1/(m(m-1)) times the coefficient of aᵐ⁻² in (a/α)ᵐ⁻¹. At α = 0, φ = w.
    for n in range(1, 10):
        L[lattice, n, 0] = w[n, 0] / q[lattice]**n
    power = a_over_alpha
    for m in range(2, 11, 2):
        for n in range(1, 10):
            if n + m <= 16:
                L[lattice, n, m//2] = -power[n, m-2] / (m*(m-1)) / q[lattice]**n
        power = times(times(power, a_over_alpha), a_over_alpha)

# The models in reference.csv number the polynomials through the appendix, P_0 to P_9 for fcc-1,
# and then P_0 to P_8 for each of the others.
polynomials = ([("fcc-1", k) for k in range(10)]
               + [(lattice, k) for lattice in ("bcc-2", "fcc-2", "sc-2") for k in range(9)])

cut_off = 0
for row in reference:
    lattice, k = polynomials[int(row["model"].removeprefix("m153m"))]
    calculated = L[lattice, int(row["power"]), k]
    source = Fraction(row["source"])
    residual = calculated - source
    row.update(actual=calculated, residual=residual,
               status="match" if abs(residual) <= Fraction(row["tolerance"]) else "mismatch")
    if row["status"] == "mismatch" and int(calculated * 10**7) == source * 10**7:
        cut_off += 1

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
print(cut_off, "others equal the calculated value cut off after seven decimals")
