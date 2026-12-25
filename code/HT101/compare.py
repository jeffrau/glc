"""Compare with Domb and Sykes, Phys. Rev. 128, 168 (1962), Appendix I.

Per spin of the fcc lattice, with q = 12 neighbours and K = J/kT, Eq. (17) is
    ln Z = ln(2s+1) + (q/2) Σ c_r(s) Kʳ/(s²ʳ r!).
The paper prints each c_r as a polynomial in X = s(s+1), for example c_2 = X²/9. reference.csv
has their values at s = 1/2 and s = 1.

Both values of c_5 disagree, and the calculated ones are 4! times the printed ones. For s = 1/2
the K⁵ term also follows from the numbers of triangles (8) and pentagons (168) per site. With
v = tanh K, ln Z contains 8v³ + 168v⁵, so the K⁵ term is 168 - 8 = 160. This gives
c_5 = 160·5!/(6·4⁵) = 25/8, as calculated. The paper has 25/192.
"""
import csv
import json
from fractions import Fraction
from math import factorial

with open("result.json") as f:
    log_Z = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

for row in reference:
    r = int(row["power"])
    calculated = log_Z[row["model"]][r] * factorial(r) / 6
    residual = calculated - float(Fraction(row["source"]))
    row.update(actual=calculated, residual=residual,
               status="match" if abs(residual) <= float(row["tolerance"]) else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
