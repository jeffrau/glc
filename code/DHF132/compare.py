"""Compare with Arlego et al., Phys. Rev. B 70, 014436 (2004), with JR = 1.

First-order triplet energies E:
    Eq. (9)   band of the clean ladder, 1 + JL cos k. Here JL = 0.1.
    Eq. (16)  one modified rung, 1 ± √(JL² + δJR²)
    Eq. (20)  two modified neighbouring rungs,
              [JL ± JL² + 2 JL δJR ± 2 δJR (1 + δJR)] / (JL ± 2 δJR)
    Eq. (17)  one modified leg bond, 1 ± [JL + (δJL/2)(1 + δJL/4JL)] / (1 + δJL/2JL)
In (16) and (20) the sign is that of δJR. The reference file has E - 1 at JL = 1/8 for each
δJR, and for both signs in Eq. (17) at δJL = 3/4.

Fig. 6, density of states with 10% modified rungs. The points are read from the solid line,
labelled NAV, an average over "typically a few thousand" random ladders of 1,000 rungs. The
paper gives no error for it, so these rows are not graded.
"""
import csv
import json
import numpy as np
from fractions import Fraction

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

equations = {"one rung": "Eq16", "two rungs": "Eq20", "one leg bond": "Eq17"}
(top,), (bottom,) = result["clean"]
shift = {("Eq9", "clean"): (top - bottom)/2}
for level in result["levels"]:
    equation = equations[level["impurity"]]
    # Copies of the impurity broaden its level to a narrow band. Periodic and antiperiodic
    # ends give the two edges of that band, and the mean is the isolated level. The band is
    # widest for two rungs with δJR = 1/16, about 2e-8, which sets the tolerance there.
    highest = np.mean([max(energies) for energies in level["energies"]])
    lowest = np.mean([min(energies) for energies in level["energies"]])
    if equation == "Eq17":  # one level above the band and one below
        shift[equation, "1"], shift[equation, "-1"] = highest, lowest
    else:
        shift[equation, str(level["dJR"])] = highest if level["dJR"] > 0 else lowest

for row in reference:
    error = ""
    if row["model"] == "NAV":
        i = result["bins"].index(float(row["x"]))
        calculated, error = result["density"][i], result["error"][i]
    else:
        calculated = shift[row["model"], row["observable"]]
    residual = calculated - float(Fraction(row["source"]))
    status = "ungraded"
    if row["tolerance"]:
        status = "match" if abs(residual) <= float(row["tolerance"]) else "mismatch"
    # The last column is the statistical error of the calculation.
    row.update(actual=calculated, residual=residual, status=status, calculation_se=error)

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
graded = [row for row in reference if row["tolerance"]]
print(sum(row["status"] == "match" for row in graded), "of", len(graded), "agree")
