"""Compare with Dalton and Wood, J. Math. Phys. 10, 1271 (1969), Appendix D.

With v1 = tanh(2J1/kT), v2 = tanh(2J2/kT) and q1, q2 first and second neighbours, the paper writes
    ln Z   = ln 2 + (q1/2) ln cosh(2J1/kT) + (q2/2) ln cosh(2J2/kT) + Σ P_rs v1ʳ v2ˢ
    kTχ/m² = 1 + 2 Σ b_rs v1ʳ v2ˢ
and prints P_rs for r+s = 3 to 7 and b_rs for r+s = 1 to 6 as formulas in q1, q2 and lattice
constants, for example b_21 = q1 q2 (3q1 - 2)/2 - 3 [T2]. Here [T2] is the number per site of
triangles with one second-neighbour bond. reference.csv has the value of each printed formula on
each lattice, with the lattice constants of Dalton, Proc. Phys. Soc. 89, 659 (1966), counted directly.

Two formulas seem to be misprinted, and this accounts for all six mismatches.
P_52 subtracts the triangle and square that share a bond, [B], with two of the outer bonds second-
neighbour. There are six ways to choose them, [B9] to [B14], and the formula skips [B11]. P_25 is
the same formula with first and second neighbours interchanged.
b_51 has 4Σ₁[C1] twice. One of them should be 4Σ₁[A1], as in b_60, b_42 and b_33.
"""
import csv
import json
from fractions import Fraction

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

def polynomial(values):
    """Coefficients of the polynomial with the given values at x = 1, 2, 3, ... (Newton's formula)."""
    def at(p, x):
        return sum(c * x**k for k, c in enumerate(p))
    p, nodes = [], [Fraction(1)]
    for x, y in enumerate(values, 1):
        step = (y - at(p, x)) / at(nodes, x)
        p = [a + step*b for a, b in zip(p + [0], nodes)]
        nodes = [a - x*b for a, b in zip([0] + nodes, nodes + [0])]  # the product of (X - x) so far
    return p

# K = atanh v = v + v³/3 + v⁵/5 + ..., so Kᵐ = Σ_n power[m][n] vⁿ.
atanh = [Fraction(n % 2, max(n, 1)) for n in range(8)]
power = [[Fraction(n == 0) for n in range(8)]]
for m in range(1, 8):
    power.append([sum(power[-1][j]*atanh[n-j] for j in range(n+1)) for n in range(8)])

def double_series(runs, degree):
    """Coefficients of v1ʳ v2ˢ, from the series in K1 at J2/J1 = 1, 2, ..., 8."""
    # The coefficient of K1ⁿ is Σ_j a[n-j, j] (J2/J1)ʲ.
    a = {}
    for n in range(degree + 1):
        for j, c in enumerate(polynomial([Fraction(run[n]) for run in runs])[:n+1]):
            a[n-j, j] = c
    return {(r, s): sum(a[i, j]*power[i][r]*power[j][s] for i in range(r+1) for j in range(s+1))
            for r, s in a}

# Neighbours q1 and q2, and the names in reference.csv for s = 0, 1, 2, ... in P_rs and b_rs.
lattices = {
    "sq":  (4, 4, [0, 1, 2, 3, 4, 52, 53, 54], [5, 6, 7, 8, 9, 55, 56]),
    "tri": (6, 6, [10, 11, 12, 13, 14, 15, 57, 58], [16, 17, 18, 19, 20, 59, 60]),
    "sc":  (6, 12, [21, 22, 23, 24, 25, 26, 61, 62], [27, 28, 29, 30, 31, 63, 64]),
    "bcc": (8, 6, [32, 33, 34, 35, 36, 65, 66, 67], [37, 38, 39, 40, 41, 68, 69]),
    "fcc": (12, 6, [42, 43, 44, 45, 46, 70, 71, 72], [47, 48, 49, 50, 51, 73, 74]),
}
series = {}
for name, (q1, q2, P_names, b_names) in lattices.items():
    P = double_series(result[name]["ln Z"], 7)
    for n in (2, 4, 6):  # ln cosh K = v²/2 + v⁴/4 + v⁶/6 + ...
        P[n, 0] -= Fraction(q1, 2*n)
        P[0, n] -= Fraction(q2, 2*n)
    b = {rs: c/2 for rs, c in double_series(result[name]["chi"], 6).items()}
    for (r, s), c in P.items():
        series[f"m064m{P_names[s]}", "pressure", r] = c
    for (r, s), c in b.items():
        series[f"m064m{b_names[s]}", "chi", r] = c

for row in reference:
    calculated = series[row["model"], row["observable"], int(row["power"])]
    residual = calculated - Fraction(row["source"])
    row.update(actual=calculated, residual=residual,
               status="match" if residual == 0 else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
