"""Compare with Fig. 2(a) of Mulanix, Almada and Khatami, Phys. Rev. B 99, 205113 (2019).

Energy per spin of the clean Ising model in units of J, against T/J. The column "power" is
the largest cluster in the sum, 16 sites for the dashed curve and 17 for the solid one.
"""
import csv
import json

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

for row in reference:
    calculated = result[row["power"]][result["T"].index(float(row["x"]))]
    residual = calculated - float(row["source"])
    row.update(actual=calculated, residual=residual,
               status="match" if abs(residual) <= float(row["tolerance"]) else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
