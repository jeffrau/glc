"""Compare with Oitmaa and Elliott, Can. J. Phys. 48, 2383 (1970).

With v = tanh K, Eq. [3.10] lists a_n in
    (1/N) ln Z = ln 2 + 4 ln cosh K + Σ_n a_n vⁿ,                                  (logz)
Eq. [2.7] the reduced susceptibility kT χ/m² in powers of v,                        (chi)
Eq. [3.11] the heat capacity C/k divided by K², in powers of v, and               (heatv)
Table IV the heat capacity C/k itself, in powers of v.                               (cv)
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

def in_v(a):
    """Rewrite a series in K as a series in v, using K = v + v³/3 + v⁵/5 + ..."""
    return substitute(a, [Fraction(n % 2, max(n, 1)) for n in range(len(a))])

ln_Z = [Fraction(c) for c in result["ln Z"]]
chi = [Fraction(c) for c in result["T chi"]]

a = in_v(ln_Z)
for n in range(2, len(a), 2):
    a[n] -= Fraction(4, n)  # 4 ln cosh K = 4 (v²/2 + v⁴/4 + v⁶/6 + ...)

# C/k = K² d²(ln Z)/dK².
C = [n*(n-1)*c for n, c in enumerate(ln_Z)]
series = {("oct", "logz"): a, ("oct", "chi"): in_v(chi),
          ("oct", "heatv"): in_v(C[2:]), ("oct", "cv"): in_v(C)}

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
