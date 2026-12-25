"""Compare with Boukraa et al., J. Phys. A 41, 455202 (2008), Sec. 2.1.

The series are in the authors' files Chi_high.ser.gz and Chi_high_w.ser.gz. With
s = sinh 2K, t = s/2 (u in the paper) and w = (s/2)/(1 + s²) = t/(1 + 4t²),
  chi    kT χ in powers of t
  chiw   χ̃/(2w) in powers of w, where Eq. (3) defines kT χ = (1/s) (1 - s⁴)^(1/4) χ̃.
Since kT χ = 1 + ..., Eq. (3) gives χ̃ = s + ... = 2w + ..., while the file starts at 1. We infer
that the file lists χ̃/(2w).
"""
import csv
import json
from fractions import Fraction
from math import comb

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

chi_K = [Fraction(c) for c in result["T chi"]]
orders = range(len(chi_K))

# K = (1/2) arcsinh 2t = t - 2t³/3 + 6t⁵/5 - ...
K = [Fraction((-1)**(n//2) * comb(n-1, n//2), n) if n % 2 else 0 for n in orders]
chi = substitute(chi_K, K)

# χ̃/(2w) = (1 + 4t²) (1 - 16t⁴)^(-1/4) kT χ, because s/(2w) = t/w = 1 + 4t².
root = [Fraction(1)] + [Fraction(0)]*(len(chi) - 1)  # (1 - 16t⁴)^(-1/4)
for n in orders[4::4]:
    root[n] = root[n-4] * Fraction(16*(n-3), n)
in_t = times(times([1, 0, 4] + [0]*(len(chi) - 3), root), chi)

# Solve t = w (1 + 4t²) order by order for t as a series in w.
t = [0, 1]
for n in orders[2:]:
    t.append(4*sum(t[j]*t[n-1-j] for j in range(n)))

series = {"chi": chi, "chiw": substitute(in_t, t)}

for row in reference:
    calculated = series[row["observable"]][int(row["power"])]
    residual = calculated - int(row["source"])
    row.update(actual=calculated, residual=residual,
               status="match" if residual == 0 else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
