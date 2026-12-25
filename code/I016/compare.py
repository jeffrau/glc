"""Compare with Oitmaa and Singh, Phys. Rev. B 93, 014424 (2016).

  energy        coefficients of αⁿ in 3e0, the energy per up triangle, Eq. (6)
  RT3_minus_Q0  coefficients of λⁿ in the difference of the energies per spin,
                Tables I and II. The model column gives S, Δ and t.
"""
import csv
import json
from fractions import Fraction

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

for row in reference:
    n = int(row["power"])
    if row["observable"] == "energy":
        calculated = result["triangles"][n]
    else:
        calculated = result[row["model"] + " RT3"][n] - result[row["model"] + " Q0"][n]
    residual = calculated - float(Fraction(row["source"]))
    row.update(actual=calculated, residual=residual,
               status="match" if abs(residual) <= float(row["tolerance"]) else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")

# The paper finds the two states degenerate through λ⁶.
models = {row["model"] for row in reference if row["observable"] == "RT3_minus_Q0"}
print("Largest difference through λ⁶:", max(abs(result[m + " RT3"][n] - result[m + " Q0"][n])
                                            for m in models for n in range(7)))
