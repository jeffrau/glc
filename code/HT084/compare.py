"""Compare with Rosner, Singh, Zheng, Oitmaa and Pickett, Phys. Rev. B 67, 014416 (2003), Table I.

With β1 = J1/kT and x = J2/J1, per spin and with J1 = 1, Eqs. (2) and (3) are
    T χ = Σ_n β1ⁿ Σ_m c_{m,n} xᵐ,   U = Σ_n β1ⁿ Σ_m e_{m,n} xᵐ.
c_{m,n} is the coefficient of J1ⁿ⁻ᵐ J2ᵐ βⁿ. U carries one more exchange, so e_{m,n} is that of
J1ⁿ⁺¹⁻ᵐ J2ᵐ βⁿ. In reference.csv "U_3" with power 5 is e_{3,5}. The paper prints ten digits
and the tolerance is half of the last one. The arithmetic is exact because c_{1,7} = -219/20480
lies exactly on that limit.
"""
import csv
import json
from fractions import Fraction

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

def polynomial(values, degree):
    """Coefficients c_m of Σ_m c_m J1^(degree-m) J2^m, by Lagrange interpolation in exact fractions."""
    runs = [(run["J1"], run["J2"]) for run in result]
    c = [0]*(degree + 1)
    for (a, b), value in list(zip(runs, values))[:degree+1]:
        # The term is the value at this run times a product that vanishes at the others.
        term = [value]
        for a2, b2 in runs[:degree+1]:
            if (a2, b2) != (a, b):
                scale = a*b2 - b*a2
                term = [(b2*x - a2*y)/scale for x, y in zip(term + [0], [0] + term)]
        c = [x + y for x, y in zip(c, term)]
    # The other runs test that the series is this polynomial.
    for (a, b), value in zip(runs, values):
        if sum(x * a**(degree-m) * b**m for m, x in enumerate(c)) != value:
            print(f"degree {degree}: J1 = {a}, J2 = {b} is off the polynomial")
    return c

series = {}
for n in range(10):
    # χ has one more power of β than T χ.
    series["Tchi", n] = polynomial([Fraction(run["chi"][n+1]) for run in result], n)
    series["U", n] = polynomial([Fraction(run["U"][n]) for run in result], n+1)

for row in reference:
    name, m = row["observable"].split("_")
    calculated = series[name, int(row["power"])][int(m)]
    residual = calculated - Fraction(row["source"])
    row.update(actual=calculated, residual=residual,
               status="match" if abs(residual) <= Fraction(row["tolerance"]) else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
