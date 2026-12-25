"""Compare with the markers in Stoudenmire et al., Phys. Rev. B 90, 235106 (2014).

Fig. 4(a) for the XY bilayer, Fig. 4(b) for spin one at D = 5.625 and the inset of Fig. 6 at D = 7.
Each shows the entropy Vα of one corner against log ℓ. "x" is the Rényi index α and "order" is
GLC's order 2ℓ - 2. The tolerance is the precision with which a marker can be read off the figure.
"""
import csv
import json

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

for row in reference:
    calculated = result[row["model"]][row["x"]][row["order"]]
    residual = calculated - float(row["source"])
    row.update(actual=calculated, residual=residual,
               status="match" if abs(residual) <= float(row["tolerance"]) else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
