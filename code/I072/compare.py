"""Compare with Zhitomirsky and Ueda, Phys. Rev. B 54, 9007 (1996).

The energy per spin in units of J1 through second order, e0 + e1 + e2, with
  energy_sum_per_spin           the two numbers in the text for J2/J1 = 0.5
  dimer_curve, plaquette_curve  points on the dashed lines of Fig. 2, against x = J2/J1
All plaquette values disagree. They equal e0 + 4 e2, which has the constant per spin and the
second-order term per plaquette. The last line printed counts these.
"""
import csv
import json

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

per_plaquette = []
for row in reference:
    block = row["model"].removesuffix("_text")
    e0, e1, e2 = result[block][row["x"] or "0.5"]  # e1 is zero
    calculated = e0 + e1 + e2
    source, tolerance = float(row["source"]), float(row["tolerance"])
    residual = calculated - source
    row.update(actual=calculated, residual=residual,
               status="match" if abs(residual) <= tolerance else "mismatch")
    if block == "plaquette":
        per_plaquette.append(abs(e0 + 4*e2 - source) <= tolerance)

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
print("e0 + 4 e2 agrees with", sum(per_plaquette), "of", len(per_plaquette), "plaquette values")
