"""Compare with the markers in Stoudenmire et al., Phys. Rev. B 90, 235106 (2014).

Fig. 4(a) for the XY bilayer, Fig. 4(b) for spin one at D = 5.625 ("S1") and the inset of Fig. 6
at D = 7 ("gapped"). Each shows the entropy of one corner against x = ln ℓ, for the Rényi index at
the end of "observable". "power" is GLC's order 2ℓ - 2. The tolerance is the precision with which
a marker can be read off the figure.
"""
import csv
import json

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

for row in reference:
    alpha = row["observable"].split("_")[-1]
    calculated = result[row["model"]][alpha][row["power"]]
    residual = calculated - float(row["source"])
    row.update(actual=calculated, residual=residual,
               status="match" if abs(residual) <= float(row["tolerance"]) else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
