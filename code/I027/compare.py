"""Compare with Oitmaa, Hamer and Zheng, Phys. Rev. B 45, 9834 (1992), Tables I-IV.

Coefficients of xⁿ per site. The models are the Heisenberg antiferromagnet on the honeycomb
lattice with spin 1/2 (half) and 1 (one), and the XY ferromagnet on the honeycomb (xy) and
triangular (tri) lattices.

  energy, gap         E0/N and the gap m, Tables I, III and IV
  moment              M, staggered for the antiferromagnets, Tables I and III
  parallel, xx        susceptibility for a field along the ordered moments, Tables I and III
  perpendicular       uniform susceptibility across the moments, Table II
  yy, zz              susceptibilities along y and z, Table IV

reference.csv follows the print. All 23 mismatches come from two slips in the tables.
Table III, honeycomb: the row printed as n = 1 is n = 2. On this lattice all three columns are
even in x, because x changes sign when one sublattice is turned by π about the ordered axis.
Table IV, triangular: the headings χyy and χzz are exchanged. At x = 1 a rotation in the xy
plane costs no energy, so χyy diverges and χzz does not. In print it is the other way round.
"""
import csv
import json
from fractions import Fraction

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

for row in reference:
    calculated = result[row["model"]][row["observable"]][int(row["power"])]
    residual = calculated - float(Fraction(row["source"]))
    row.update(actual=calculated, residual=residual,
               status="match" if abs(residual) <= float(row["tolerance"]) else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
