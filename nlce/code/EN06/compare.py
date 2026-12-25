"""Compare with the markers in Kallin et al., J. Stat. Mech. (2014) P06009, Figs. 5 and 6.

  energy     Fig. 5, ground-state energy per site in units of J, against x = 1/ℓ
  corner_α   Fig. 6, entropy of one corner for Rényi index α, against x = ln ℓ
The rectangles are ordered by ℓ = O_1 = (nx + ny)/2 ("arithmetic") or ℓ = √O_2 = √(nx·ny) ("area").
The column "power" is GLC's order, which is 2ℓ - 2 or ℓ². The tolerance is the precision with
which a marker can be read off the figure.
"""
import csv
import json

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

for row in reference:
    ordering, quantity = row["observable"].split("_", 1)  # for example "area" and "corner_1.5"
    calculated = result[ordering][quantity][row["power"]]
    residual = calculated - float(row["source"])
    row.update(actual=calculated, residual=residual,
               status="match" if abs(residual) <= float(row["tolerance"]) else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
