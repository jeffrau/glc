"""Compare with Rapaport, J. Phys. A 7, 1918 (1974), Section 3 and Appendix.

The paper prints 1/χ and χ in powers of w = tanh K, where χ = Σ_r <σ_0 σ_r> is the
susceptibility per spin without its factor of βm².
"""
import csv
import json
from fractions import Fraction

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

def in_w(a):
    """Rewrite a series in K as a series in w = tanh K, using K = w + w³/3 + w⁵/5 + ..."""
    total = [Fraction(0)]*len(a)
    for c in reversed(a):  # Multiply by K and add the next coefficient.
        total = [c] + [sum(total[n-j]/j for j in range(1, n+1, 2)) for n in range(1, len(a))]
    return total

chi = in_w([Fraction(c) for c in result["T chi"]])

# Solve inverse × χ = 1 one power at a time. The first coefficient of χ is one.
inverse = [Fraction(1)]
for n in range(1, len(chi)):
    inverse.append(-sum(chi[j]*inverse[n-j] for j in range(1, n+1)))

series = {("fcc_ising", "chi"): chi, ("fcc_ising", "invchi"): inverse}

for row in reference:
    calculated = series[row["model"], row["observable"]][int(row["power"])]
    residual = calculated - Fraction(row["source"])
    row.update(actual=calculated, residual=residual,
               status="match" if residual == 0 else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
