"""Compare with Ferer, Aidinejad and Velgakis, J. Appl. Phys. 55, 2438 (1984), Eq. (2).

The equation gives -βF per spin in powers of K. The paper does not state the length of the spins.
The first term, 3K², requires √3, the length used in the authors' earlier paper,
Phys. Rev. B 27, 314 (1983). Going from unit spins to length √3 replaces K by 3K.
"""
import csv
import json
from fractions import Fraction

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

series = {("tri_xy", "logz"): [3**n * Fraction(c) for n, c in enumerate(result["log Z"])]}

for row in reference:
    calculated = series[row["model"], row["observable"]][int(row["power"])]
    residual = calculated - Fraction(row["source"])
    row.update(actual=calculated, residual=residual,
               status="match" if abs(residual) <= Fraction(row["tolerance"]) else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
