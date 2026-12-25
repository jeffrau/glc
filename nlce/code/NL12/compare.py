"""Compare with Fig. 14(b,c) of Smith et al., Phys. Rev. B 108, 054438 (2023).

Heat capacity in J/(K mol Ce) in a field of 1 T (heat1) and 2 T (heat2) along [1, -1, 0], from
the bare sum through four tetrahedra. It can be negative at low temperature, where the
expansion has not converged. The paper's curves are too.
"""
import csv
import json

R = 8.31446261815324  # J/(K mol)

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

for row in reference:
    run = result[row["model"]]
    calculated = R*run["heat"][run["T"].index(float(row["x"]))]
    residual = calculated - float(row["source"])
    row.update(actual=calculated, residual=residual,
               status="match" if abs(residual) <= float(row["tolerance"]) else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
