"""Compare with Sykes and Hunter, J. Phys. A 7, 1589 (1974), Eq. (3.4).

With v = tanh K and 𝒩 bonds on N sites, Eq. (2.1) defines L by
    ln Z = N ln 2 + 𝒩 ln cosh K + L.
Eq. (3.4) holds for any graph or lattice,
    L/N = p3 v³ + p4 v⁴ + p5 v⁵ + (p6 - p5a - p3/2) v⁶ + ...
Here p3, p4, p5 and p6 are the numbers of triangles, squares, pentagons and hexagons per site,
and p5a counts squares with one diagonal. Other bonds between the same sites are allowed.
The paper does not evaluate these numbers for a lattice.
Counting closed paths of bonds gives

    name in reference.csv    lattice        p3  p4  p5  p5a  p6
    m096m0                   square          0   1   0   0    2
    m096m1                   simple cubic    0   3   0   0   22
    m096m2                   triangular      2   3   6   3   15

and reference.csv lists the resulting coefficients of Eq. (3.4).
"""
import csv
import json
from fractions import Fraction

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

# K = atanh v = v + v³/3 + v⁵/5 + ..., so Kᵐ = Σ_n power[m][n] vⁿ.
size = 7
atanh = [Fraction(n % 2, max(n, 1)) for n in range(size)]
power = [[Fraction(n == 0) for n in range(size)]]
for m in range(1, size):
    power.append([sum(power[-1][j]*atanh[n-j] for j in range(n+1)) for n in range(size)])

# ln cosh K = -ln(1 - v²)/2 = v²/2 + v⁴/4 + v⁶/6 + ...
ln_cosh = [0, 0, Fraction(1, 2), 0, Fraction(1, 4), 0, Fraction(1, 6)]

series = {}
for model, lattice, bonds_per_site in [("m096m0", "square", 2), ("m096m1", "simple cubic", 3),
                                       ("m096m2", "triangular", 3)]:
    ln_z = [Fraction(c) for c in result[lattice]]
    for n in range(1, size):
        series[model, n] = sum(ln_z[m]*power[m][n] for m in range(1, n+1)) - bonds_per_site*ln_cosh[n]

for row in reference:
    calculated = series[row["model"], int(row["power"])]
    residual = calculated - int(row["source"])
    row.update(actual=calculated, residual=residual,
               status="match" if residual == 0 else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
