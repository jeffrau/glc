"""Compare with Böhm and Leschke, Physica A 199, 116 (1993), Tables I-III.

Table I is the XXX chain ("XXXz"). Tables II and III are the z and x correlations of the
XX chain ("XXz" and "XXx"). They print the integers 2ˡ M_2l(n), with n the distance.
For spin 1 the paper takes Js² = (3/2) J², Eq. (4), and <SᵅSᵅ> = 2/3. The moments of
<Sᵅ_0 Sᵅ_n(t)> for Js = 1 therefore have to be multiplied by
    2ˡ (3/2)ˡ / (2/3) = (3/2) 3ˡ.
The tolerance allows for rounding errors. It is at most 2·10⁻¹³ of the printed integer and
always less than half a unit.
"""
import csv
import json
from decimal import Decimal

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

for row in reference:
    n, order = row["observable"].removeprefix("r"), int(row["power"])
    moment = Decimal(result[row["model"]][n][order])
    calculated = moment * 3 / 2 * 3**(order//2)
    residual = calculated - int(row["source"])
    row.update(actual=calculated, residual=residual,
               status="match" if abs(residual) <= float(row["tolerance"]) else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
