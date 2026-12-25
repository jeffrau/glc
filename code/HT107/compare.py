"""Compare with Moriya, Prog. Theor. Phys. 16, 23 (1956), Eqs. (3.10)–(3.13).

The paper writes the autocorrelation as
    <Sᶻ(t) Sᶻ> = X/3 [1 - i t βJ ω_e η1 (1 - βJ η2) - ½ t² ω_e² {1 - βJ η2 + ½ (βJ)² η3}],
with X = S(S+1). The factor J in the linear term is missing in Eq. (3.10) and present in (3.14).
So, with J = 1,
    M_1 = X/3 ω_e η1 (β - β² η2),   M_2 = X/3 ω_e² (1 - β η2 + ½ β² η3),
    ω_e² = 2zX/3,   η1² = zX/6,   η2 = z'X/3 - 1/4,
    η3 = (X + ½)²/5 + X (z - 2z' - 1)/6 + (4z''/9 - 1/3) X².
reference.csv has these values for z, z', z'' = 6, 0, 2 (simple cubic) and 8, 0, 6 (bcc).
"""
import csv
import json
from fractions import Fraction

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

for row in reference:
    calculated = result[row["model"]][row["observable"]][int(row["power"])]
    residual = calculated - float(Fraction(row["source"]))
    row.update(actual=calculated, residual=residual,
               status="match" if abs(residual) <= float(row["tolerance"]) else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
