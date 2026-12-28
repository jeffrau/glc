"""Energy per spin in units of J, Fig. 8 at order seven.

The caption gives k = 3. If this selects the first transformed increment,
the Euler average acts on the cumulative energies E₂ through E₇. Other
interpretations of k are compared at the same coordinates in euler.csv.
"""
import csv
import json
import math
import glc

with open("result.json") as f:
    data = json.load(f)
with open("reference.csv") as f:
    rows = list(csv.DictReader(f))

# The bare series is a direct comparison. All Euler variants are estimates.
starts = {"first term 3": 3, "last three terms": 5, "leave three terms": 4,
          "through third differences": 4, "all tetrahedra": 1}
alternatives = []
for row in rows:
    i = data["T"].index(float(row["x"]))
    increments = [order[i] for order in data["energy"]]
    ref = float(row["source"])
    width = float(row["allowance"])
    if row["observable"] == "bare":
        value = math.fsum(increments)
        row["status"] = "match" if abs(value-ref) <= width else "mismatch"
    else:
        for rule, start in starts.items():
            trial = glc.euler(increments=increments, start=start)
            alternatives.append(dict(T=row["x"], rule=rule, paper=ref, energy=trial,
                                     difference=trial-ref, allowance=width, inside=abs(trial-ref) <= width))
        value = glc.euler(increments=increments, start=3)
        row["status"] = "ungraded"
    row.update(actual=value, residual=value-ref)

for name, table in [("comparison", rows), ("euler", alternatives)]:
    with open(name+".csv", "w", newline="") as f:
        writer = csv.DictWriter(f, table[0])
        writer.writeheader()
        writer.writerows(table)
