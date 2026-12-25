"""Compare with Hamer and Irving, J. Phys. A 17, 1649 (1984), Fig. 1, broken curves.

  chi        (b) susceptibility -(1/N) ∂²w₀/∂h², Eq. (2.4)
  curvature  (a) labelled "specific heat", defined in Eq. (2.3) as -(x²/N) ∂²w₀/∂x²
The curves in (a) start at 1.5 for x = 0, where Eq. (2.3) gives zero. They are compared
with -(1/N) ∂²w₀/∂x², without the factor x². The column "power" holds the cut-off L.
"""
import csv
import json

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

literal = []  # Does Fig. 1(a) agree with Eq. (2.3) as printed?
for row in reference:
    calculated = result[row["x"]][row["observable"]][int(row["power"]) - 1]
    residual = calculated - float(row["source"])
    row.update(actual=calculated, residual=residual,
               status="match" if abs(residual) <= float(row["tolerance"]) else "mismatch")
    if row["observable"] == "curvature":
        with_x2 = float(row["x"])**2 * calculated
        literal.append(abs(with_x2 - float(row["source"])) <= float(row["tolerance"]))

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
print(sum(literal), "of", len(literal), "in Fig. 1(a) agree with the factor x² of Eq. (2.3)")
