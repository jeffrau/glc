"""Compare with Barnes, Phys. Rev. B 67, 024412 (2003), Eqs. (A8) to (A11).

Eq. (A8) gives the magnon energy ω(k) = Σ_l a_l(α) cos(lk) of the ladder through α⁶.
The other equations follow from it. k0 is the inflection point, where ω''(k0) = 0,
    (A9) k0,    (A10) 2ω(k0),    (A11) ω', ω''' and ω'''' at k0.
"""
import csv
import json
import math
from fractions import Fraction
import numpy as np

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

# Fourier coefficients. a[l][n] is the coefficient of cos(lk) αⁿ.
k = 2*np.pi*np.array(result["momenta"])[:, 0]
cosines = np.cos(np.outer(range(7), k))
cosines[1:] *= 2
a = cosines @ np.array(result["energy"]) / len(k)

def derivative(n, d):
    """n-th derivative of ω at k = π/2 + d through α⁶, by Taylor expansion in d(α)."""
    total, power = np.zeros(7), np.eye(7)[0]  # power = dᵐ
    for m in range(7):
        slopes = [l**(n + m)*math.cos((l + n + m)*math.pi/2) for l in range(7)]
        total += np.convolve(power, slopes @ a)[:7]/math.factorial(m)
        power = np.convolve(power, d)[:7]
    return total

# Solve ω''(π/2 + d) = 0. ω''' starts with α, so each step fixes one more power of d.
d = np.zeros(7)
for step in range(6):
    d[:6] -= derivative(2, d)[1:]
d[6] = 0  # needs ω''' at a higher order

calculated = {f"a{l}": a[l] for l in range(7)}
calculated |= {"k0": d, "2ω(k0)": 2*derivative(0, d), "ω'(k0)": derivative(1, d),
               "ω'''(k0)": derivative(3, d), "ω''''(k0)": derivative(4, d)}

for row in reference:
    value = calculated[row["observable"]][int(row["power"])]
    residual = value - float(Fraction(row["source"]))
    row.update(actual=value, residual=residual,
               status="match" if abs(residual) <= float(row["tolerance"]) else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
