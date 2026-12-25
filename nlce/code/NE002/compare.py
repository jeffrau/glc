"""Compare with the red markers in Fig. 1 of Rigol, Phys. Rev. E 90, 031301(R) (2014).

  f1a ... f1d   <σᶻ_1 σᶻ_2> in the diagonal ensemble at Δ = 1, 4, 7 and 10
  f1e ... f1h   <σᶻ_1 σᶻ_3> at the same Δ
"model" is Δ, and "power" is the length l of the longest chain. The tolerance is the size of the
marker.
"""
import csv
import json

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

for row in reference:
    pair = "first" if row["observable"] in ("f1a", "f1b", "f1c", "f1d") else "second"
    calculated = result[row["model"]][pair][row["power"]]
    residual = calculated - float(row["source"])
    row.update(actual=calculated, residual=residual,
               status="match" if abs(residual) <= float(row["tolerance"]) else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
