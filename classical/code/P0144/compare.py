"""Compare with Guttmann and Enting, J. Phys. A 26, 807 (1993), Table 2, last column.

The table lists the coefficients of Φ(v) in powers of v = tanh K, where the partition
function per site is
    Z = 2 (cosh K)³ Φ(v),                                                       (16), (17)
with one factor cosh K for each of the three bonds per site. Odd powers of v vanish.
"""
import csv
import json
from fractions import Fraction

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

def in_v(a):
    """Rewrite a series in K as a series in v = tanh K, using K = v + v³/3 + v⁵/5 + ..."""
    total = [Fraction(0)]*len(a)
    for c in reversed(a):  # Multiply by K and add the next coefficient.
        total = [c] + [sum(total[n-j]/j for j in range(1, n+1, 2)) for n in range(1, len(a))]
    return total

def exponential(a):
    """exp of the power series a, which has no constant term."""
    c = [1]
    for n in range(1, len(a)):
        c.append(sum(j*a[j]*c[n-j] for j in range(1, n+1)) / n)
    return c

# ln Φ = ln Z - ln 2 - 3 ln cosh K, with ln cosh K = v²/2 + v⁴/4 + v⁶/6 + ...
# GLC's series leaves out the constant ln 2.
log_Phi = in_v([Fraction(c) for c in result["log Z"]])
for n in range(2, len(log_Phi), 2):
    log_Phi[n] -= Fraction(3, n)

series = {("sc_ising", "partition"): exponential(log_Phi)}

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
