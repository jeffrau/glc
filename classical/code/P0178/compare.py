"""Compare with McKenzie, J. Phys. A 16, 2875 (1983), Tables 1-3.

For spin 1/2 the variables are v = tanh K and τ = tanh h, with h = mH/kT.
  energy    c_n in -2U/J = 2 d(ln Z)/dK = Σ c_n vⁿ, Table 1 and Eq. (3a)
  four      d_n in ∂⁴(ln Z)/∂h⁴ = -2 Σ d_n vⁿ, Table 1 and Eq. (2e)
  linear    coefficient of vⁿ τ in the magnetization M/m = ∂(ln Z)/∂h, Table 2
  cubic     coefficient of vⁿ τ³ in the same series
For spin 1 the variable is K.
  internal  c_n in -2U/J = 2 d(ln Z)/dK = Σ c_n Kⁿ, Table 3
"""
import csv
import json
from fractions import Fraction

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

def times(a, b):
    """Product of two power series."""
    return [sum(a[j]*b[n-j] for j in range(n+1)) for n in range(min(len(a), len(b)))]

def in_v(a):
    """Rewrite a series in K as a series in v, using K = v + v³/3 + v⁵/5 + ..."""
    K = [Fraction(n % 2, max(n, 1)) for n in range(len(a))]
    total = [Fraction(0)]*len(a)
    for c in reversed(a):
        total = times(total, K)
        total[0] += c
    return total

def energy(ln_Z):
    """2 d(ln Z)/dK."""
    return [2*n*Fraction(c) for n, c in enumerate(ln_Z)][1:]

chi = in_v([Fraction(c) for c in result["second derivative"]])
chi4 = in_v([Fraction(c) for c in result["fourth derivative"]])

series = {
    ("fcc", "energy"): in_v(energy(result["ln Z"])),
    ("fcc", "four"): [-c/2 for c in chi4],
    # M/m = χ h + χ₄ h³/6 + ... with h = τ + τ³/3 + ...
    ("fcc", "linear"): chi,
    ("fcc", "cubic"): [a/3 + b/6 for a, b in zip(chi, chi4)],
    ("energyS2", "internal"): energy(result["ln Z, spin 1"]),
}

for row in reference:
    calculated = series[row["model"], row["observable"]][int(row["power"])]
    residual = calculated - Fraction(row["source"])
    row.update(actual=calculated, residual=residual,
               status="match" if abs(residual) <= Fraction(row["tolerance"]) else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
