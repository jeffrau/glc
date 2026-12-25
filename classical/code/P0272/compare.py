"""Compare with Reed, J. Phys. C 11, L979 (1978), Table 1.

The table lists the numbers A_kml in
    χ_q = 1 + Σ_k Σ_m Σ_l A_kml dᵐ nˡ (W/n²)ᵏ / [(n+8)(n+6)(n+4)²(n+2)⁴],  W = β²,
for n-component spins in d dimensions. Its first column, headed n, is k. In reference.csv d2n5 is
the term d² n⁵ and the power is k.

From a bond and a square to the lattice. Let C_ij = [<S_i·S_j>²]. If two parts of a graph share
only the site v, rotational symmetry gives <S_i·S_j> = <S_i·S_v><S_v·S_j> for i and j on
either side of v. The bonds of the two parts are independent, so C_ij = C_iv C_vj. The matrix
C⁻¹ - 1 is then the sum of those of the two parts, and 1/χ_q is 1 plus a sum over graphs
without such a cut site. Each bond appears at least twice, because J_ij and -J_ij are equally
likely. So through W⁵ these graphs have at most five bonds, which leaves the bond and the square.
"""
import csv
import json
from fractions import Fraction
import numpy as np

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

def multiply(a, b):
    """Product of two power series, through the tenth power of β or the fifth of W."""
    return np.convolve(a, b)[:len(a)]

def inverse(series):
    """1/series, for a power series that starts with 1."""
    out = [Fraction(1)]
    for k in range(1, len(series)):
        out.append(-sum(series[j]*out[k-j] for j in range(1, k + 1)))
    return np.array(out)

def correlation(log_Z, bonds):
    """-J_ij <S_i·S_j> for neighbours, the same on every bond, from d(log Z)/dβ. Here |J_ij| = 1."""
    return np.array([k*Fraction(log_Z[k])/bonds for k in range(1, 11)] + [Fraction(0)])

def polynomial(values):
    """Coefficients of the polynomial with the given values at 1, 2, 3, ..."""
    total = 0
    for i, value in enumerate(values, start=1):
        term = np.array([Fraction(value)])
        for j in range(1, len(values) + 1):
            if j != i:
                term = np.convolve(term, [Fraction(-j, i - j), Fraction(1, i - j)])
        total = total + term
    return total

one = np.array([Fraction(1)] + [Fraction(0)]*5)
gaussian = [1, 1, 3, 15, 105, 945]  # averages of J²ᵏ

chi = {}
for n in range(1, 10):
    run = result[str(n)]

    # Bond. x is the average of <S_1·S_2>², in powers of W.
    t2 = multiply(*[correlation(run["bond"], 1)]*2)
    x = t2[::2]*gaussian

    # Square with |J| = 1, Σ_r <S_0·S_r>² over the other three corners. The mean over the two
    # signs keeps the terms with an even power of each of the four J's.
    square = 0
    for sign in ("even", "odd"):
        side = correlation(run[sign]["log Z"], 4)
        # The diagonal starts at β², so its square needs no power above β⁸.
        diagonal = np.array([Fraction(c) for c in run[sign]["S0.S2"]] + [Fraction(0)]*2)
        square = square + (2*multiply(side, side) + multiply(diagonal, diagonal))/2
    # Without all four bonds, S_0 and S_r are joined by one of the two paths between them.
    paths = 2*(t2 + multiply(t2, t2) + multiply(t2, multiply(t2, t2)))
    four_bonds = (square - paths)[::2]
    # These terms have J₁²J₂²J₃²J₄², with average 1, at W⁴ and one J⁴, with average 3, at W⁵.
    sum_square = 2*(x + multiply(x, x) + multiply(x, multiply(x, x))) + four_bonds*[0, 0, 0, 0, 1, 3]

    # Σ_j (C⁻¹ - 1)_ij at one site of the bond, and the same for the square less its two bonds.
    bond = inverse(one + x) - one
    square = inverse(one + sum_square) - one - 2*bond
    for d in range(1, 7):
        # Each site belongs to 2d bonds and 2d(d - 1) squares.
        chi[n, d] = inverse(one + 2*d*bond + 2*d*(d - 1)*square)

A = {}
for k in range(1, 6):
    in_d = []
    for n in range(1, 10):
        denominator = (n + 8)*(n + 6)*(n + 4)**2*(n + 2)**4
        in_d.append(polynomial([chi[n, d][k]*n**(2*k)*denominator for d in range(1, 7)]))
    for m in range(6):
        for l, a in enumerate(polynomial([c[m] for c in in_d])):
            A[f"d{m}n{l}", k] = a

for row in reference:
    calculated = A[row["model"], int(row["power"])]
    residual = calculated - Fraction(row["source"])
    row.update(actual=calculated, residual=residual,
               status="match" if abs(residual) <= Fraction(row["tolerance"]) else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
