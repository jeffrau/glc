"""Compare with Zheng, Oitmaa and Hamer, J. Phys. A 27, 5425 (1994), Tables 2 and 3.

  sc, bcc, fcc                 coefficients of xⁿ in the disordered phase, Table 2
  sc_weak, bcc_weak, fcc_weak  coefficients of λⁿ in the ordered phase, Table 3. The table is
                               in powers of λ², so n is twice the printed power.
Per site: the ground-state energy, the susceptibility to h (Table 2) or h' (Table 3), and the
magnetization M = <σᶻ>/2. The gap is at zero momentum.
"""
import csv
import json
from fractions import Fraction

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

for row in reference:
    # Some coefficients are fractions such as -73/16, in the table or from GLC.
    calculated = Fraction(result[row["model"]][row["observable"]][int(row["power"])])
    residual = calculated - Fraction(row["source"])
    row.update(actual=float(calculated), residual=float(residual),
               status="match" if abs(residual) <= Fraction(row["tolerance"]) else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
