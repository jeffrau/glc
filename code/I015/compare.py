"""Compare with Fjærestad et al., Phys. Rev. B 75, 174447 (2007).

The table of magnon coefficients (Table I in the journal, Table II in the preprint)
lists c_{r,m,n}, defined by Eq. (11),
    ω(k)/J' = Σ_r λʳ Σ_{m,n} c_{r,m,n} cos(m kx/2) cos(n √3 ky/2).
So c is the sum of the hopping amplitudes over the displacements (±m/2, ±n√3/2).
Here r is the power column and the observable is c_m_n.
"""
import csv
import json
import numpy as np

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

c = {}
for (u, v), t in result["hopping"]:
    # Displacement u (1/2, √3/2) + v (1/2, -√3/2).
    name = f"c_{abs(u + v)}_{abs(u - v)}"
    c[name] = c.get(name, 0) + np.array(t)

for row in reference:
    calculated = c[row["observable"]][int(row["power"])]
    residual = calculated - float(row["source"])
    row.update(actual=calculated, residual=residual,
               status="match" if abs(residual) <= float(row["tolerance"]) else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
