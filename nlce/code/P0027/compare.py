"""Compare with Khatami, Phys. Rev. B 94, 125114 (2016), Fig. 6(d).

Staggered structure factor of the Heisenberg model against the order of the expansion, which is
the number of sites in the largest cluster, at five temperatures T/J.
"""
import csv
import json

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

for row in reference:
    order, at = int(row["power"]), result["T"].index(float(row["temperature"]))
    calculated = result["S_AF"][order - 1][at]
    residual = calculated - float(row["source"])
    row.update(actual=calculated, residual=residual,
               status="match" if abs(residual) <= float(row["tolerance"]) else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
