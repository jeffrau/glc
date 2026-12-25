"""Compare with McKenzie, J. Phys. A 8, L102 (1975), the series below Eq. (1).

The paper gives the reduced susceptibility χ₀ = Σ_r <σ_0 σ_r> in powers of v = tanh(J/kT).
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

# T χ is a series in K = J/kT. Insert K = v + v³/3 + v⁵/5 + ...
chi = [Fraction(c) for c in result["T chi"]]
K = [Fraction(n % 2, max(n, 1)) for n in range(len(chi))]
series = {("fcc_ising", "chi"): substitute(chi, K)}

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
