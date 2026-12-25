"""Compare with the markers in Kallin et al., J. Stat. Mech. (2014) P06009, Figs. 5 and 6.

  energy   Fig. 5, ground-state energy per site in units of J
  Vα       Fig. 6, entropy of one corner for Rényi index α
"average" and "area" are the paper's two ways to order the rectangles, O_1 = (nx + ny)/2 and
O_2 = nx·ny. "cutoff" is GLC's order. "x" is the paper's length ℓ, equal to O_1 or √O_2.
The tolerance is the precision with which a marker can be read off the figure.
"""
import csv
import json

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

for row in reference:
    quantity = row["observable"].split("_")[0]  # "energy" or "V1.5"
    calculated = result[row["model"]][quantity][row["cutoff"]]
    residual = calculated - float(row["source"])
    row.update(actual=calculated, residual=residual,
               status="match" if abs(residual) <= float(row["tolerance"]) else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
