"""Compare with Viswanathan, J. Stat. Mech. (2021) 073104, arXiv:2104.03430, Eqs. (58) and (59).

Λ counts multipolygons, which are sets of bonds with an even number at every site,
    Z = 2 cosh K1 cosh K2 Λ(t1, t2) per site,  t1 = tanh K1,  t2 = tanh K2.
Eq. (58) gives Λ(t1, t2) and Eq. (59) gives Λ(t, t). Model rowm holds the terms with t1ᵐ, and
power is that of t2.
"""
import csv
import json
from fractions import Fraction
import numpy as np

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

def interpolate(x, y):
    """Coefficients of the polynomial that takes the values y at the points x."""
    total = np.array([Fraction(0)]*len(x))
    for i in range(len(x)):
        term = np.array([Fraction(y[i])])
        for j in range(len(x)):
            if j != i:
                term = (np.append(0, term) - x[j]*np.append(term, 0)) / (x[i] - x[j])
        total += term
    return total

def powers_of_K(N):
    """Matrix P with Kʲ = Σ_n P[n, j] tⁿ, where K = t + t³/3 + t⁵/5 + ..."""
    K = np.array([Fraction(n % 2, max(n, 1)) for n in range(N + 1)])
    P = np.array([[Fraction(int(n == j == 0)) for j in range(N + 1)] for n in range(N + 1)])
    for j in range(1, N + 1):
        P[:, j] = np.convolve(P[:, j-1], K)[:N+1]
    return P

def ln_cosh(N):
    """ln cosh K = t²/2 + t⁴/4 + t⁶/6 + ..."""
    return np.array([Fraction(1, n) if n and n % 2 == 0 else Fraction(0) for n in range(N + 1)])

# Coefficients of ln Λ. GLC leaves out ln 2.
# At order n in K1, the term K1ⁿ⁻²ᵏ K2²ᵏ is the one with J2²ᵏ.
in_K = np.full((13, 13), Fraction(0))
for n in range(2, 13, 2):
    samples = [(int(J2)**2, series[n]) for J2, series in result["J2"].items()][:n//2 + 1]
    in_K[n - 2*np.arange(n//2 + 1), 2*np.arange(n//2 + 1)] = interpolate(*zip(*samples))
P = powers_of_K(12)
ln_L = P @ in_K @ P.T
ln_L[:, 0] -= ln_cosh(12)
ln_L[0, :] -= ln_cosh(12)

# Exponentiate up to twelve bonds, using m Λ_m = Σ_k k (ln Λ)_k Λ_(m-k) for the total number m.
L = {(0, 0): Fraction(1)}
for m in range(2, 13, 2):
    for i in range(0, m + 1, 2):
        j = m - i
        L[i, j] = sum((a+b) * ln_L[a, b] * L[i-a, j-b] for a in range(0, i + 1, 2)
                      for b in range(0, j + 1, 2) if a + b) / m
series = {(f"row{i}", j): c for (i, j), c in L.items()}

# The same for t1 = t2.
ln_L = powers_of_K(24) @ [Fraction(c) for c in result["isotropic"]] - 2*ln_cosh(24)
L = [Fraction(1)]
for m in range(1, 25):
    L.append(sum(k*ln_L[k]*L[m-k] for k in range(1, m + 1)) / m)
    series["iso", m] = L[m]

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
