"""Compare with Hutak et al., Eur. Phys. J. B 96, 50 (2023), Eq. (4.1) and Appendix B.

Heat capacity c = Σ_i d_i βⁱ and susceptibility Σ_i c_i βⁱ per site, with
    d_i = Σ_{j=0..i} d_{i,j} J1ⁱ⁻ʲ J2ʲ,   c_i = Σ_{j=0..i-1} c_{i,j} J1ⁱ⁻¹⁻ʲ J2ʲ.
Eq. (B.1) prints J1ⁱ⁻ʲ in c_i as well. That is one power too many: c_i has i - 1 factors of
the exchange, since one power of β belongs to the field.
The paper calls the susceptibility χ₀ = 3χ_zz. The printed c₁ = 1/4 is that of χ_zz, the response
of Sᶻ to a field along z, and χ_zz is compared here.
In reference.csv "equal" is Eq. (4.1), J1 = J2 = 1, and "appendix" is d_{i,j} or c_{i,j},
with i as the power and j in the name.
"""
import csv
import json
from fractions import Fraction

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

def polynomial(points):
    """Coefficients of the polynomial through the given points (x, y)."""
    total, basis = [Fraction(0)]*len(points), [Fraction(1)]  # basis = Π (x - earlier points)
    def value(p, x):
        return sum(a*x**k for k, a in enumerate(p))
    for x, y in points:
        step = (y - value(total, x))/value(basis, x)
        for k, b in enumerate(basis):
            total[k] += step*b
        basis = [a - x*b for a, b in zip([0] + basis, basis + [0])]
    return total

series = {}
for name, quantity in [("d", "c"), ("c", "chi_zz")]:
    for i in range(1, 14):
        points = [(int(J2), Fraction(run[quantity][i])) for J2, run in result.items()]
        series["equal", name, i] = dict(points)[1]
        for j, coefficient in enumerate(polynomial(points)):  # powers of J2 at J1 = 1
            series["appendix", f"{name}_{j}", i] = coefficient

for row in reference:
    calculated = series[row["model"], row["observable"], int(row["power"])]
    residual = calculated - Fraction(row["source"])
    row.update(actual=calculated, residual=residual,
               status="match" if abs(residual) <= Fraction(row["tolerance"]) else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")

# Powers of J2 beyond the number of exchange factors must vanish. The fit does not assume it.
# βⁱ has i of them in the heat capacity and i - 1 in χ, where one power of β is from the field.
extra = [series["appendix", f"{name}_{j}", i] for name, field in [("d", 0), ("c", 1)]
         for i in range(1, 14) for j in range(i - field + 1, 14)]
print(len(extra), "higher powers of J2 checked,", "all zero" if not any(extra) else "NOT all zero")
