"""Compare with Honecker, Phys. Rev. B 59, 6790 (1999), Eqs. (10) and (12) to (15).

  p2, p3, p4  gap and edges of the plateau at 1 - 2/p, over J, in powers of J′/J
  inv3, inv4  edges of the same plateaus, over J′, in powers of J/J′. Eqs. (14) and (15)
              print h/J, so the coefficient of (J/J′)ⁿ here belongs to (J′/J)¹⁻ⁿ there.
An excitation that lowers Sᶻ by one costs h - h_lower. One that raises it costs h_upper - h.
"""
import csv
import json

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

series = {}
for model, edges in result.items():
    for edge, run in edges.items():
        sign = -1 if edge == "lower" else 1
        series[model, edge] = [sign*c for c in run["excitation"]]
        series[model, edge][0] += run["h"]

for row in reference:
    calculated = series[row["model"], row["observable"]][int(row["power"])]
    residual = calculated - float(row["source"])
    row.update(actual=calculated, residual=residual,
               status="match" if abs(residual) <= float(row["tolerance"]) else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
