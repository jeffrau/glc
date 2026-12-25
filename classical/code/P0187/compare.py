"""Compare with Oitmaa, Hamer and Zheng, Series Expansion Methods (2006), Chapter 2.

High-temperature series in v = tanh K with K = J/kT:
  tri logz      (1/N) ln Z - ln 2 - 3 ln cosh K, Eq. (2.35)
  tri raw       (1/N) ln Z in powers of K, Eq. (2.8)
  tri, sc chi   kT χ = Σ_r <σ_0 σ_r>, Eqs. (2.18) and (2.19)
  tri inverse   1/(kT χ), Eq. (2.37)
  sc ratio      χ_n/χ_(n-1), the crosses in Fig. 2.7
  sc critical, residue   pole and residue of the Padé approximants [M,M] to d(ln χ)/dv,
                Table 2.4. They use χ through v^(2M+1). The column headed γ holds the
                residue, which is -γ.
"""
import csv
import json
from fractions import Fraction
import glc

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
        total[0] += Fraction(c)
    return total

# GLC leaves out ln 2, and ln cosh K = v²/2 + v⁴/4 + v⁶/6 + ...
ln_Z = in_v(result["tri"]["ln Z"])
chi = in_v(result["tri"]["T chi"])
chi_sc = in_v(result["sc"]["T chi"])
inverse = [Fraction(1)]
for n in range(1, len(chi)):
    inverse.append(-sum(chi[j]*inverse[n-j] for j in range(1, n+1)))
series = {
    ("tri", "raw"): [Fraction(c) for c in result["tri"]["ln Z"]],
    ("tri", "logz"): [c - (Fraction(3, n) if n and n % 2 == 0 else 0) for n, c in enumerate(ln_Z)],
    ("tri", "chi"): chi,
    ("tri", "inverse"): inverse,
    ("sc", "chi"): chi_sc,
    ("sc", "ratio"): [None] + [chi_sc[n]/chi_sc[n-1] for n in range(1, len(chi_sc))],
    ("sc", "critical"): {},
    ("sc", "residue"): {},
}
for M in (5, 6, 7):
    fit = glc.dlog_pade([float(c) for c in chi_sc[:2*M+2]], M, M)
    v_c = min(pole.real for pole in fit.poles if pole.real > 0 and abs(pole.imag) < 1e-10)
    series["sc", "critical"][2*M+1] = v_c
    series["sc", "residue"][2*M+1] = glc.pade_residue(fit, v_c).real

for row in reference:
    if row["observable"] == "ratio":
        n = round(1/float(row["x"]))  # Fig. 2.7 is plotted against 1/n.
    else:
        n = int(row["power"])
    calculated = series[row["model"], row["observable"]][n]
    residual = calculated - Fraction(row["source"])
    row.update(actual=calculated, residual=residual,
               status="match" if abs(residual) <= Fraction(row["tolerance"]) else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
