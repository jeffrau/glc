"""Compare with Rae, J. Phys. A 8, 347 (1975), Eqs. (25), (28), (31), (35) and (37)-(40).

In the couplings a, b and c, the pair correlations of the component with coupling J are
    [(νJ/3) (1 - ν²J²/15 + 8ν²A/225)]ʳ (1/3) (1 + 2ν²A/45),  A = 3J² - a² - b² - c²,
which follows from l² = a² - c² and k²l² = a² - b² in Eq. (3). ("9.25" in the paper is 9×25.)
Each formula drops a relative correction of order ν⁴. The susceptibilities and
    -<H>/N = a <x_j x_{j+1}> + b <y_j y_{j+1}> + c <z_j z_{j+1}>
are sums of these correlations. reference.csv holds the values at (a, b, c) = (3, -2, 1)
("xyz") and (-4, 3, 2) ("mixed"). There "x2" is <x_j x_{j+2}>.
"""
import csv
import json
from fractions import Fraction

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

for row in reference:
    calculated = Fraction(result[row["model"]][row["observable"]][int(row["power"])])
    if row["observable"] == "energy":  # The paper gives -<H>/N.
        calculated = -calculated
    residual = calculated - Fraction(row["source"])
    row.update(actual=calculated, residual=residual,
               status="match" if residual == 0 else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
