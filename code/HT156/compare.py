"""Compare with Betts, Elliott and Ditzian, Can. J. Phys. 49, 1327 (1971), Eqs. [2.3], [2.4], [2.6].

The fluctuations in zero field, in units of the moment m, are
    Y₀ = <M_x²>/N,  Y₂ = (3 <M_x²>² - <M_x⁴>)/(2N).
Y₂ is -1/2 times the fourth cumulant of M_x per spin.

At first order Y₀ is 1 + z <σˣ_i σˣ_j> with z neighbours. The printed terms 3K (z = 6) and 2K
(z = 4) mean <σˣ_i σˣ_j> = K/2, so the bond energy is -(J⊥/2)(σˣσˣ + σʸσʸ). Eq. [2.1] has twice that.
Rogiers et al., Can. J. Phys. 56, 409 (1978), use this bond energy and find the same series for Y₀.

The K⁶ and K⁷ coefficients of Y₂ disagree. Rogiers et al. report errors in them. Their Tables 4a
and 5a give 13335.8375 and 35445.6077, the same as GLC.
"""
import csv
import json
from fractions import Fraction

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

for row in reference:
    n = int(row["power"])
    if row["observable"] == "Y0":
        calculated = Fraction(result[row["model"]]["second"][n])
    else:
        # Rounding error is far below 10⁻⁸. Remove it, because most printed coefficients are exact.
        calculated = Fraction(str(round(-result[row["model"]]["fourth"][n]/2, 8)))
    residual = calculated - Fraction(row["source"])
    row.update(actual=calculated, residual=residual,
               status="match" if abs(residual) <= Fraction(row["tolerance"]) else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
