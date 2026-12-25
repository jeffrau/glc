"""Compare with Betts, Elliott and Lee, Phys. Lett. A 29, 150 (1969), the series on pp. 150-151.

The paper gives (1/N) ln Z and the specific heat C/k per spin in powers of K = J/kT. A
coefficient printed with dots is cut off, so it allows one unit in its last digit.

The printed C/k is n(n-1) times the printed, cut-off coefficient of Kⁿ in ln Z. Its mismatches
therefore repeat the ones of ln Z, and at K⁹ show the lost digits. The later paper, Can. J.
Phys. 48, 1566 (1970), changes the K⁸ and K¹⁰ terms of ln Z to 97.6053 and 1025.526, as here.
"""
import csv
import json
from fractions import Fraction

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

for row in reference:
    calculated = Fraction(result[row["observable"]][int(row["power"])])
    residual = calculated - Fraction(row["source"])
    row.update(actual=calculated, residual=residual,
               status="match" if abs(residual) <= Fraction(row["tolerance"]) else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
