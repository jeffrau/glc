"""Compare with Singh, Melko and Oitmaa, Phys. Rev. B 86, 075106 (2012), supplement.

  high_line    Table I,   coefficients of (J/h)ⁿ per unit length of the boundary
  low_line     Table II,  coefficients of (h/J)ⁿ per unit length of the boundary
  high_corner  Table III, coefficients of (J/h)ⁿ from corners
  low_corner   Table IV,  coefficients of (h/J)ⁿ from corners
The paper adds the entropies of two opposite quadrants and subtracts those of two half planes.
That leaves two corners. The paper calls the result a single corner, but Tables III and IV list the
sum of two. Later papers with Singh as an author say so: Phys. Rev. Lett. 110, 135702, note 21, for
the coefficient of the logarithm, and arXiv:1406.0185, note 38, for the series. GLC gives one corner.

At low field the line terms and all but one of the corner terms differ from the print beyond its
last digit. The first line term is exactly 1/18432 = 5.425347e-5, against 5.425349e-5 in Table II:
two neighbours across the boundary flip together with the amplitude 1/48 - (1/8)² = 1/192 in units
of (h/J)², and S_2 = 2 (1/192)². The reason for the differences at higher powers is not known.
"""
import csv
import json

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

corners = 2  # in Tables III and IV
for row in reference:
    calculated = result[row["observable"]][int(row["power"])]
    if row["observable"].endswith("corner"):
        calculated *= corners
    residual = calculated - float(row["source"])
    row.update(actual=calculated, residual=residual,
               status="match" if abs(residual) <= float(row["tolerance"]) else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
