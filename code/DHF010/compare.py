"""Compare with Powalski et al., Phys. Rev. B 87, 054404 (2013).

The paper prints the one-particle gap in units of 2h as a power series in x = J/(2h), with
exact fractions. Triangular lattice, Eq. (5), and kagome lattice, Eq. (11), which is Eq. (8)
of the preprint. GLC gives the same series for each band at the gap momentum.
"""
import csv
import json
from fractions import Fraction

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

# The gap is the lowest band. On the kagome lattice the linear term is -2x for one band and
# +x for the other two.
gap = {f"tfim_{lattice}": min(bands, key=lambda energy: energy[1])
       for lattice, bands in result.items()}

for row in reference:
    calculated = gap[row["model"]][int(row["power"])]
    residual = calculated - float(Fraction(row["source"]))
    row.update(actual=calculated, residual=residual,
               status="match" if abs(residual) <= float(row["tolerance"]) else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
