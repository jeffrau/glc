"""Compare with Bhanot, Creutz, Glässner and Schilling, Phys. Rev. B 49, 12909 (1994), Table 2.

With t = tanh β the table lists f_k in the logarithm of the partition function per site,
    (1/V) ln Z = ln(2 cosh³β) + Σ_k f_k tᵏ.
Eq. (4) prints the first term as 2 cosh³β, without the logarithm.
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

# Rewrite the series in β as a series in t, using β = t + t³/3 + t⁵/5 + ...
ln_Z = [Fraction(c) for c in result["ln Z"]]  # GLC leaves out the constant ln 2.
beta = [Fraction(n % 2, max(n, 1)) for n in range(len(ln_Z))]
f = [Fraction(0)]*len(ln_Z)
for c in reversed(ln_Z):
    f = times(f, beta)
    f[0] += c

# Remove 3 ln cosh β = 3 (t²/2 + t⁴/4 + t⁶/6 + ...).
for k in range(2, len(f), 2):
    f[k] -= Fraction(3, k)

for row in reference:
    calculated = f[int(row["power"])]
    residual = calculated - Fraction(row["source"])
    row.update(actual=calculated, residual=residual,
               status="match" if residual == 0 else "mismatch")

with open("comparison.csv", "w", newline="") as file:
    writer = csv.DictWriter(file, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
