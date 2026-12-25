"""Compare with Lee, Westwanski and Wang, J. Appl. Phys. 53, 1934 (1982), Table I.

The paper expands about the mean field h_m = h + 24 J M, with M = <Sᶻ> and 12 neighbours, Eq. (8).
With K = J/kT and b = ½ tanh(h_m/2kT), Table I lists polynomials in b for each power of K,
    -ΔF/kT = Σ A_nm b^(2m) Kⁿ,  M = Σ B_nm b^(2m+1) Kⁿ,  kT χ = kT ∂M/∂h = Σ C_nm b^(2m) Kⁿ.  (4)-(6)
ΔF is the free energy without that of free spins in the field h_m, Eq. (3).

Eight entries of A disagree, all in sign. Table I itself shows that their minus signs are missing,
because the definitions imply M = b + (1/4 - b²) ∂(-ΔF/kT)/∂b, and B agrees throughout.
"""
import csv
import json
from fractions import Fraction
from math import factorial
import numpy as np

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

# A series in K and b is a table of coefficients, f[n, p] for Kⁿ b^p.
zero = np.full((9, 20), Fraction(0))
one, K, b, b2 = zero.copy(), zero.copy(), zero.copy(), zero.copy()
one[0, 0] = K[1, 0] = b[0, 1] = b2[0, 2] = Fraction(1)

def times(f, g):
    """Product of two series."""
    return np.array([sum(np.convolve(f[k], g[n-k])[:20] for k in range(n+1)) for n in range(9)])

def slope(f):
    """∂f/∂x with x = h/kT and b = ½ tanh(x/2), so that ∂b/∂x = 1/4 - b²."""
    by_b = zero.copy()
    by_b[:, :-1] = f[:, 1:] * np.arange(1, 20)  # ∂f/∂b
    return by_b/4 - times(b2, by_b)

# First ln Z at the applied field x = h/kT, with b = ½ tanh(x/2), leaving out K⁰. With σ = 2Sᶻ
# a bond has the energy -(J/2) σσ' and the field the energy -(h/2) σ, so
#     ln Z = Σ_j (x/2)^j/j! Σ_n (K/2)ⁿ × (coefficient n of the jth derivative).
# Order Kⁿ is a polynomial in b of degree 2n. The derivatives in result.json fix all of it for
# n ≤ 5, and the powers up to 16 - n above that.
half_x = zero.copy()
half_x[0] = [Fraction(2**p, p) if p % 2 else Fraction(0) for p in range(20)]  # x/2 = atanh(2b)
ln_Z, power = zero.copy(), one
for j in range(0, 11, 2):
    for n in range(1, 9):
        if j <= min(2*n, 16-n):
            ln_Z[n] += power[0] * Fraction(result[str(j)][n]) / (2**n * factorial(j))
    power = times(times(power, half_x), half_x)
for n in range(1, 9):
    ln_Z[n, min(2*n, 16-n)+1:] = Fraction(0)

def shifted(f, M):
    """f at the applied field x - 24KM, written in terms of the mean field x, as a Taylor series."""
    total, power = f, one
    for j in range(1, 9):
        f = slope(f)
        power = times(power, times(K, -24*M)) / j
        total = total + times(power, f)
    return total

# M solves M = M(x - 24KM). Each step makes one more order in K correct.
M_applied = b + slope(ln_Z)
M = b
for _ in range(8):
    M = shifted(M_applied, M)
chi = shifted(slope(M_applied), M)

# -ΔF/kT is ln Z at the applied field, less that of free spins in the mean field, ln 2cosh(x/2),
# plus 12KM² for the constant in Eq. (3). The derivative of ln 2cosh(x/2) is b.
minus_F = shifted(ln_Z, M) + 12*times(K, times(M, M))
f, power = b, one
for j in range(1, 9):  # ln 2cosh at x - 24KM less its value at x
    power = times(power, times(K, -24*M)) / j
    minus_F = minus_F + times(power, f)
    f = slope(f)

# The models in reference.csv count through the rows m of Table I, for the pressure -ΔF/kT,
# χ and M in turn: m140m0, m140m1 and m140m2 are m = 0. The power is n.
tables = {"pressure": minus_F, "chi": chi, "magnetization": M}

for row in reference:
    m = int(row["model"].removeprefix("m140m")) // 3
    p = 2*m + 1 if row["observable"] == "magnetization" else 2*m
    calculated = tables[row["observable"]][int(row["power"]), p]
    residual = calculated - Fraction(row["source"])
    row.update(actual=calculated, residual=residual,
               status="match" if abs(residual) <= Fraction(row["tolerance"]) else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
