"""Compare with Pardini and Singh, Phys. Rev. B 79, 094413 (2009), Fig. 3.

The figure shows the partial sums of the series for 2<Sᶻ> at λ = 1, against α = 1/√(1 + N). Only
even powers of λ occur, and the sum at N goes through λ^(2N). In reference.csv the model is the
row R, or the bulk (R = ∞ in the figure), and x is N. The values are the centres of the plotted
symbols and the tolerance is 0.15 points of the PDF drawing.
"""
import csv
import json

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

for row in reference:
    N = int(row["x"])
    calculated = sum(result[row["model"]][:2*N + 1])
    residual = calculated - float(row["source"])
    row.update(actual=calculated, residual=residual,
               status="match" if abs(residual) <= float(row["tolerance"]) else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
