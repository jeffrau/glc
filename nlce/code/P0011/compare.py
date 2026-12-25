"""Compare with the curves in Khatami and Rigol, J. Phys.: Conf. Ser. 402, 012018 (2012), Fig. 4.

Heat capacity, entropy and uniform susceptibility per spin with J1 = k_B = 1, summed through seven
or eight dimers (the column "power"). The figure shows these sums without resummation.
"""
import csv
import json

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

for row in reference:
    at = result["T"].index(float(row["x"]))
    calculated = result[row["observable"]][int(row["power"]) - 1][at]
    residual = calculated - float(row["source"])
    row.update(actual=calculated, residual=residual,
               status="match" if abs(residual) <= float(row["tolerance"]) else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
