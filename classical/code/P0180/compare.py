"""Compare with Ghosh and Shrock, Phys. Rev. B 30, 19 (1984), Eqs. (11)-(19).

The paper expands <σ_00 σ_nn> = Σ_k c_{n,k} xᵏ in x = tanh²K, Eq. (10). Eqs. (11), (12) and
(16)-(19) give c_{n,k} as a function of n for k ≤ n+5, and c_{1,7} = 2038 is given separately.
reference.csv holds the values for n = 1 to 6 and k ≤ 7.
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

def in_w(a):
    """Rewrite a series in K as a series in w = tanh K, using K = w + w³/3 + w⁵/5 + ..."""
    K = [Fraction(n % 2, max(n, 1)) for n in range(len(a))]
    total = [Fraction(0)]*len(a)
    for c in reversed(a):
        total = times(total, K)
        total[0] += Fraction(c)
    return total

# Only even powers of w appear, so every second coefficient belongs to a power of x.
c = {model: in_w(correlation)[::2] for model, correlation in result.items()}

for row in reference:
    calculated = c[row["model"]][int(row["power"])]
    residual = calculated - Fraction(row["source"])
    row.update(actual=calculated, residual=residual,
               status="match" if residual == 0 else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
