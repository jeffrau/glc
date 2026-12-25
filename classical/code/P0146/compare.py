"""Compare with Domb and Sykes, J. Math. Phys. 2, 63 (1961), Appendix, simple cubic lattice.

The paper prints the reduced susceptibility χ = Σ_r <σ_0 σ_r> in powers of w = tanh K.
Orders 10 and 11 are compared with the corrected values in the erratum,
J. Math. Phys. 3, 586 (1962). The first printing has 8306670 and 38972214.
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

series = {("sc_ising", "chi"): in_w([Fraction(c) for c in result["T chi"]])}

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
