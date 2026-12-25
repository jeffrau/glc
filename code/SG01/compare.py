"""Compare with the series published with Singh and Young, Phys. Rev. E 96, 022139 (2017).

Coefficients of x = (J/h_T)² at h_T = 1 for the square lattice, averaged over the signs of J_ij:
    χ_SG = (1/N) Σ_ij [χ_ij²],  Eq. (3), as chi_SG,
    S(0) = (1/N) Σ_ij [<σᶻ_i σᶻ_j>²],  Eq. (2), as S0,
    χ_m = (1/N) Σ_i [χ_iiᵐ],  Eq. (5), for m = 1 to 100, as local.
The x⁵ term of S(0) is 1237499/8192 here. The published decimal differs by 1 × 10⁻¹⁰.
"""
import csv
import json
from itertools import product
import numpy as np

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

def multiply(a, b):
    """Product of two power series, cut at their order."""
    return np.convolve(a, b)[:len(a)]

def probability(frustrated, L, patterns):
    """Fraction of all patterns that are translations, rotations or reflections of this one."""
    images = {frozenset(((a*x + dx) % L, (b*y + dy) % L) for x, y in squares)
              for squares in (frustrated, [(y, x) for x, y in frustrated])
              for a, b, dx, dy in product((1, -1), (1, -1), range(L), range(L))}
    return len(images)/patterns

chi_SG = np.zeros(9)  # in powers of J
local = np.zeros((101, 5))
for pattern, responses in result["response"].items():
    squares = [(k % 2, k // 2) for k in range(4) if pattern[k] == "-"]
    p = probability(squares, 2, 2**4)
    response = {(dx, dy): np.array(chi) for dx, dy, chi in responses}
    chi_00 = response[0, 0]
    for r, both in response.items():
        # All sites are equivalent in the L = 2 patterns, so χ_rr = χ_00.
        chi = chi_00 if r == (0, 0) else both/2 - chi_00[:len(both)]
        chi = np.pad(chi, (0, 9 - len(chi)))
        chi_SG += p * multiply(chi, chi)
    power = np.array([1, 0, 0, 0, 0])
    for m in range(1, 101):
        power = multiply(power, chi_00[::2])  # χ_00 is even in J.
        local[m] += p * power

S0 = np.zeros(11)
for horizontal, vertical, pairs in result["pairs"]:
    h = {(k % 3, k // 3): sign == "-" for k, sign in enumerate(horizontal)}
    v = {(k % 3, k // 3): sign == "-" for k, sign in enumerate(vertical)}
    squares = [(x, y) for x, y in h
               if (h[x, y] + h[x, (y + 1) % 3] + v[x, y] + v[(x + 1) % 3, y]) % 2]
    # On the periodic tile the number of frustrated squares is even.
    p = probability(squares, 3, 2**8)
    for pair in pairs:  # all pairs with i in one cell of nine sites, including i = j
        c = np.append(pair, 0)
        S0 += p * multiply(c, c)
S0 /= 9

series = {("square", "chi_SG"): chi_SG[::2], ("square", "S0"): S0[::2]}
for m in range(1, 101):
    series[f"m{m}", "local"] = local[m]

for row in reference:
    calculated = series[row["model"], row["observable"]][int(row["power"])]
    residual = calculated - float(row["source"])
    row.update(actual=calculated, residual=residual,
               status="match" if abs(residual) <= float(row["tolerance"]) else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
