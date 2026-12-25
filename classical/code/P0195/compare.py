"""Compare with Ferer and Wortis, Phys. Rev. B 6, 3426 (1972), Table XIV.

The table expands the inverse of Γ(k) = Σ_r exp(-ik·r) (<σ_0 σ_r> - <σ_0><σ_r>), Eq. (3.5),
    1/Γ(k) = Σ 𝓗(j1, j2, j3, m, n) (2 cos kx/b)^j1 (2 cos ky/b)^j2 (2 cos kz/b)^j3 Kᵐ hⁿ,
with one entry for all permutations of (j1, j2, j3). The comparison is at k = 0, where every
2 cos is 2. For each m and n, reference.csv has the sum of 2^(j1+j2+j3) 𝓗 over the table and all
permutations. Its tolerance adds up half a unit in the last digit of each entry in the same way,
and the sums are rounded two digits beyond it.
The names "m083m0" to "m083m8" are n = 0, 2, 4 for sc, then for bcc, then for fcc.

Ten sums disagree. Six differ only in the last digits: the table often drops digits instead of
rounding, and the authors mention round-off errors. The fcc sum at K⁸h⁴ agrees if the entry
6707253.3327309 for (3,1,0) is a misprint for 670725.33327309. The second moment that the authors
print in Table IV, 6Λ₄ at K⁸, also needs the smaller value. The authors suspect an error in fcc
at K¹². For sc and bcc at K⁹h⁴ the table contradicts itself: the correlations that follow from it
break the identity <σ_0²> = 1, which holds at every other order. These last tests of the table
are not part of this script.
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

def inverse(a):
    """Power series 1/a."""
    c = [1/a[0]]
    for n in range(1, len(a)):
        c.append(-sum(a[j]*c[n-j] for j in range(1, n+1)) / a[0])
    return c

series = {}
for i, name in enumerate(["sc", "bcc", "fcc"]):
    # Γ(0) = G0 + G2 h² + G4 h⁴ + ..., from the derivatives of ln Z of order 2, 4 and 6.
    G0 = [Fraction(c) for c in result[name]["2"]]
    G2 = [Fraction(c)/2 for c in result[name]["4"]]
    G4 = [Fraction(c)/24 for c in result[name]["6"]]

    # 1/Γ(0) = I0 + I2 h² + I4 h⁴ + ..., from Γ(0) times 1/Γ(0) = 1 in each power of h.
    I0 = inverse(G0)
    I2 = [-c for c in times(I0, times(G2, I0))]
    I4 = [-a - b for a, b in zip(times(I0, times(G4, I0)), times(I0, times(G2, I2)))]
    for n, coefficients in enumerate([I0, I2, I4]):
        series[f"m083m{3*i + n}"] = coefficients

for row in reference:
    calculated = series[row["model"]][int(row["power"])]
    residual = calculated - Fraction(row["source"])
    row.update(actual=calculated, residual=residual,
               status="match" if abs(residual) <= Fraction(row["tolerance"]) else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
