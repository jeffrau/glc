"""Compare with Singh and Huse, Phys. Rev. B 40, 7247 (1989).

  rho  Zρ = 4 ρs, Eq. (11)
  chi  Zχ = 8 χ⊥, Eq. (12)
  rz   Zρ as a series in z = 2x/(1 + x)
  cz   Zc² = Zρ/Zχ as a series in z

Eq. (9) gives ρs = E''(θ) - <x Sˣ_i Sˣ_{i+1} + Sᶻ_i Sᶻ_{i+1}> for one bond along the twist.
Eq. (9) is written for x = 1 and does not show the factor x. Without it Eq. (11) would
have a term linear in x, and it has none.
The energy per site is E = 2 <Sᶻ_i Sᶻ_j + 2x Sˣ_i Sˣ_j>, for two bonds per site, and
dE/dx = 4 <Sˣ_i Sˣ_j>. So the expectation value above is E/2 - (x/4) dE/dx.
"""
import csv
import json
from fractions import Fraction
from numpy.polynomial import Polynomial

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

E, twist, chi = [Polynomial(result[name]) for name in ("energy", "twist", "chi")]
x = Polynomial([0, 1])
Z_rho = 4*twist - 2*E + x*E.deriv()
Z_chi = 8*chi

# Solve Zc² Zχ = Zρ for one coefficient after another.
Z_c2 = []
for n in range(8):
    Z_c2.append((Z_rho.coef[n] - sum(Z_c2[k]*Z_chi.coef[n-k] for k in range(n))) / Z_chi.coef[0])

x_of_z = Polynomial([0] + [1/2**n for n in range(1, 8)])  # x = z/(2 - z)
series = {"rho": Z_rho, "chi": Z_chi, "rz": Z_rho(x_of_z), "cz": Polynomial(Z_c2)(x_of_z)}

for row in reference:
    calculated = series[row["observable"]].coef[int(row["power"])]
    residual = calculated - float(Fraction(row["source"]))
    row.update(actual=calculated, residual=residual,
               status="match" if abs(residual) <= float(row["tolerance"]) else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
