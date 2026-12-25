"""Compare with Ditzian and Betts, Phys. Lett. A 32, 152 (1970), the series on p. 152.

The paper prints the fourth-order fluctuation in zero field, in units of the moment m,
    Y₂ = (3 <M_x²>² - <M_x⁴>)/(2N) = 1 + 24 K + 339 K² + 3656 K³ + ...
This is -1/2 times the fourth cumulant of M_x per spin.

The K⁶ coefficient disagrees. Rogiers et al., Can. J. Phys. 56, 409 (1978), report an error in it.
Their Tables 4b and 5b give 2010188.0917, the same as GLC.
"""
import csv
import json

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

for row in reference:
    # Rounding error is far below 10⁻⁸. Remove it, because most printed coefficients are exact.
    calculated = round(-result[row["model"]][int(row["power"])]/2, 8)
    residual = calculated - float(row["source"])
    row.update(actual=calculated, residual=residual,
               status="match" if abs(residual) <= float(row["tolerance"]) else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
