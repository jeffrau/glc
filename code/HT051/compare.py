"""Compare with Betts, Salevsky and Rogiers, J. Phys. A 14, 531 (1981), Eqs. (11) and (12).

Density of vortices and antivortices per site, Eq. (5), for neighbours i and j,
    <V²> = (2 - 3 <σˣ_i σˣ_j>)/4 = 1/2 + E/4,
because the energy per site is E = -3 <σˣ_i σˣ_j> in units of J.
Density of vortex-antivortex pairs per site, Eq. (7), with the sites of Fig. 2,
    32 <P> = 12 - 30 <σˣ_1 σˣ_2> + 12 <σˣ_2 σˣ_4> + 3 <σˣ_1 σˣ_2 σˣ_3 σˣ_4> - 9 <σˣ_1 σʸ_2 σˣ_3 σʸ_4>.
Both are series in K = J/k_B T.
"""
import csv
import json
from fractions import Fraction

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

vortices = [Fraction(E)/4 for E in result["energy"]]
vortices[0] += Fraction(1, 2)

C = result["correlations"]
pairs = [(-30*a + 12*b + 3*c - 9*d)/32
         for a, b, c, d in zip(C["x1 x2"], C["x2 x4"], C["x1 x2 x3 x4"], C["x1 y2 x3 y4"])]
pairs[0] += 12/32

for row in reference:
    density = vortices if row["observable"] == "vortex" else pairs
    calculated = density[int(row["power"])]
    residual = calculated - Fraction(row["source"])
    row.update(actual=calculated, residual=residual,
               status="match" if abs(residual) <= Fraction(row["tolerance"]) else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
