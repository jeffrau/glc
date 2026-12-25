"""Compare with Singh, Phys. Rev. B 105, 064406 (2022), Figs. 2 to 5.

  Szz  staggered structure factor, Fig. 2     S    entropy, Fig. 4
  C    heat capacity, Fig. 3                  chi  uniform susceptibility, Fig. 5
Dotted lines include five bonds and solid lines six. The paper does not define S(π, π) or
the unit of χ. One spin component, Σ_r (-1)^r <Sᶻ_0 Sᶻ_r>, and a magnetic moment of one are
inferred from the size of the curves.

Each curve is compared at the value of Δ/J printed beside it. Fig. 2 agrees, but Figs. 3 to 5
do not. The last lines test if the labels 2.3, 2.4, 2.5 and 3.0 stand for other values.
"""
import csv
import json

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

def curve(Delta, row):
    """Calculated value at this Δ/J for the quantity, order and temperature of the row."""
    run = result[Delta + "_" + row["power"]]
    return run[row["observable"]][run["T"].index(float(row["x"]))]

for row in reference:
    calculated = curve(row["model"], row)
    residual = calculated - float(row["source"])
    row.update(actual=calculated, residual=residual,
               status="match" if abs(residual) <= float(row["tolerance"]) else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")

others = {"2.3": "2.1", "2.4": "2.3", "2.5": "3.0", "3.0": "5.0"}  # printed Δ/J: other Δ/J
rows = [row for row in reference if row["observable"] != "Szz"]
agree = [abs(curve(others[row["model"]], row) - float(row["source"])) <= float(row["tolerance"])
         for row in rows]
print("Figs. 3 to 5:", sum(row["status"] == "match" for row in rows), "of", len(rows),
      "agree at the printed Δ/J and", sum(agree), "at the other values")
