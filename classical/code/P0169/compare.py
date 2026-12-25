"""Compare with Betts and Ditzian, Can. J. Phys. 46, 971 (1968).

With v = tanh K, Eq. [3] lists a_n in
    (1/N) ln Z = ln 2 + 3 ln cosh K + Σ_n a_n vⁿ,                                  (logz)
Eq. [4] the energy per site E/J in powers of v,                                  (energy)
Eq. [6] the heat capacity C/k divided by K², in powers of v,                      (heatv)
Eq. [7] the heat capacity C/k in powers of K, and                                 (heatk)
Eq. [10] the reduced susceptibility kT χ/m² in powers of v. Its first term, 1,
is missing in the paper.                                                           (chi)

Three terms differ. Eq. [10] prints 4744862 v¹⁰, but the correct number is 4752054. The terms
K¹⁰ and K¹¹ of Eq. [7] are off in the last printed digits.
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

def in_v(a):
    """Rewrite a series in K as a series in v, using K = v + v³/3 + v⁵/5 + ..."""
    K = [Fraction(n % 2, max(n, 1)) for n in range(len(a))]
    total = [Fraction(0)]*len(a)
    for c in reversed(a):
        total = times(total, K)
        total[0] += c
    return total

ln_Z = [Fraction(c) for c in result["ln Z"]]
chi = [Fraction(c) for c in result["T chi"]]

a = in_v(ln_Z)
for n in range(2, len(a), 2):
    a[n] -= Fraction(3, n)  # 3 ln cosh K = 3 (v²/2 + v⁴/4 + v⁶/6 + ...)

# E/J = -d(ln Z)/dK and C/k = K² d²(ln Z)/dK².
E = [-n*c for n, c in enumerate(ln_Z)][1:]
C = [n*(n-1)*c for n, c in enumerate(ln_Z)]
series = {("pyro", "logz"): a, ("pyro", "energy"): in_v(E), ("pyro", "heatv"): in_v(C[2:]),
          ("pyro", "heatk"): C, ("pyro", "chi"): in_v(chi)}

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
