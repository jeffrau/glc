"""Compare with Smith et al., Phys. Rev. Lett. 135, 086702 (2025), Fig. S13(e).

The figure shows the susceptibility M/h in emu/(mol Ce Oe) for (Ja, Jb, Jc) and (Jb, Ja, Jc).
At θ = 0 both have the same magnetization, calculated here with g = 2.11 as printed.

The curves are 1.22 times larger. The paper gives no reason. Two factors of this size are
  2.57/2.11 = 1.218   if the moment, unlike the Zeeman term, has the crystal-field value of g
  √(3/2)    = 1.225   if the moment is not projected onto the field direction.
Both are guesses, so no reading is graded. "actual" contains the first factor, "same_g" none.
"""
import csv
import json
import numpy as np

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

emu_per_mol = 6.02214076e23 * 9.2740100783e-21  # one μ_B per Ce
oersted = 100  # the field of 0.01 T

for row in reference:
    M = result["M"][result["T"].index(float(row["x"]))]  # μ_B per Ce
    chi = M * emu_per_mol / oersted
    calculated = chi * 2.57/2.11
    row.update(actual=calculated, residual=calculated - float(row["source"]), same_g=chi,
               status="ungraded")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)

paper, width, chi = [np.array([float(row[k]) for row in reference])
                     for k in ("source", "resolution", "same_g")]
for name, factor in [("1", 1), ("2.57/2.11", 2.57/2.11), ("√(3/2)", np.sqrt(3/2))]:
    inside = abs(factor*chi - paper) <= width
    print(f"times {name}: {sum(inside)} of {len(paper)} within the width of the drawn line")
