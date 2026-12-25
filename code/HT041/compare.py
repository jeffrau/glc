"""Compare with Schmidt, Lohmann and Richter, arXiv:1012.4166, Eqs. (41)-(43) and (52)-(55).

The equations give the coefficients a_2 to a_4 of ln Z and c_2 to c_5 of χ. The paper also has
a_5, a_6 and c_6, which are not compared. Each coefficient is a sum of polynomials in r = s(s+1)
times numbers G_ν, for example a_2 = r² G_2/6. For equal exchange 1 between neighbours, G_ν counts
the ways to place graph ν of Table 1 on the lattice.
reference.csv has the sums per spin, with these counts per spin:
    chain   G_5 = G_10 = G_16 = 2 and G_7 = G_13 = G_14 = G_19 = G_21 = 0. The others are 1.
    square  G_1 = G_2 = G_4 = G_9 = 2, G_3 = G_12 = 6, G_5 = G_10 = G_13 = 12,
            G_8 = G_15 = 18, G_16 = 36, G_21 = 1, G_22 = 50 and G_7 = G_14 = G_19 = 0.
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
