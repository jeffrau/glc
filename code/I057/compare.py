"""Compare with Sirker, Zheng, Sushkov and Oitmaa, Phys. Rev. B 73, 184420 (2006), Table I.

The table has the coefficients of x^n in the singlet and triplet gaps, Δs/J1 and Δt/J1, of the
plaquette state in Fig. 4(c), for g = J2/J1 = 0.25 and 0.45. GLC gives the same coefficients.

Every coefficient from x² to x⁵ disagrees, and the reason is not known. The two triplet slopes,
-5/6 and -13/30, miss by less than one unit in the last printed digit.
"""
import csv
import json

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

for row in reference:
    model, gap = row["observable"].split("_")  # for example g25_singlet
    calculated = result[model][gap][int(row["power"])]
    residual = calculated - float(row["source"])
    row.update(actual=calculated, residual=residual,
               status="match" if abs(residual) <= float(row["tolerance"]) else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
