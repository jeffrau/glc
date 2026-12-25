"""Compare with Domb and Sykes, Proc. R. Soc. A 240, 214 (1957), Eqs. (3) and (14), Tables 1 and 4.

Table 1 (s = 1/2), Eq. (14) and Table 4 (fcc, larger s) give f_n in Eq. (13),
    χ = (N m²/kT) (s+1)/3s Σ f_n (J/kT)ⁿ = (N m²/s²kT) Σ_r <Sᶻ_0 Sᶻ_r>.
For s = 1/2, Eq. (3) writes the same series in v = tanh(J/2kT) and prints the bracket in
    Σ f_n (J/kT)ⁿ = (1 - σv)⁻² [1 - (σ-1)v - σv² + ...],
where σ+1 is the number of neighbours. In reference.csv "fcc3" is the fcc lattice with 2s = 3,
and the values for s = 3/2, 2 and 5/2 come from the polynomials in Eq. (14).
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
    """Rewrite a series in J/kT as a series in v, using J/kT = 2(v + v³/3 + v⁵/5 + ...)."""
    J_over_kT = [Fraction(2*(n % 2), max(n, 1)) for n in range(len(a))]
    total = [Fraction(0)]*len(a)
    for c in reversed(a):
        total = times(total, J_over_kT)
        total[0] += c
    return total

series = {}
for model, total in result.items():
    s = Fraction(int(model[-1]), 2)
    # GLC expands in J/(2s²kT).
    series[model, "chi"] = [3/(s*(s+1)) * Fraction(c) / (2*s*s)**n for n, c in enumerate(total)]

for model, sigma in [("sq1", 3), ("sc1", 5), ("bcc1", 7), ("tri1", 5), ("fcc1", 11)]:
    chi = in_v(series[model, "chi"])
    denominator = [1, -2*sigma, sigma**2] + [0]*(len(chi) - 3)  # (1 - σv)²
    series[model, "bracket"] = times(denominator, chi)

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
