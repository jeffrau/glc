"""Compare with Guttmann and Enting, J. Phys. A 27, 8007 (1994), the coefficient a_24.

The paper writes the partition function per site as
    Z = 2 cosh³(J/kT) Φ(v),  Φ(v) = Σ_n a_n vⁿ,  v = tanh(J/kT).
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

def substitute(a, x):
    """The power series a_0 + a_1 x + a_2 x² + ..., where x is a power series itself."""
    total = [Fraction(0)]*len(x)
    for c in reversed(a):
        total = times(total, x)
        total[0] += c
    return total

# ln Z is a series in K = J/kT. Insert K = v + v³/3 + v⁵/5 + ...
ln_Z = [Fraction(c) for c in result["ln Z"]]
K = [Fraction(n % 2, max(n, 1)) for n in range(len(ln_Z))]
ln_Phi = substitute(ln_Z, K)
for n in range(2, len(ln_Phi), 2):
    ln_Phi[n] -= Fraction(3, n)  # 3 ln cosh K = 3 (v²/2 + v⁴/4 + v⁶/6 + ...)

# Exponentiate, using Φ' = (ln Φ)' Φ.
Phi = [Fraction(1)]
for n in range(1, len(ln_Phi)):
    Phi.append(sum(j*ln_Phi[j]*Phi[n-j] for j in range(1, n+1)) / n)

series = {("sc_ising", "partition"): Phi}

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
