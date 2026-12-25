"""Compare with Stolze and Brandt, Z. Phys. B 77, 111 (1989), Table 1.

The table prints the moments of <σᶻ_0(t) σᶻ_r(0)> as polynomials with integer coefficients c,
    M_2l(r) = Σ c Jxᵃ Jyᵇ Jzᵈ,  a + b + d = 2l.
The model "r12" stands for r = (1, 2). The calculated integers come from a fit to the
couplings in result.json, all with Jx = 1.
"""
import csv
import json
import numpy as np

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

Jy = np.array([run["Jy"] for run in result], dtype=float)
Jz = np.array([run["Jz"] for run in result], dtype=float)

calculated = {}
for order in range(2, 11, 2):
    powers = [(b, d) for b in range(order+1) for d in range(order-b+1)]
    terms = np.array([Jy**b * Jz**d for b, d in powers])
    # Divide by |J|^order to give strong and weak couplings the same weight.
    scale = (1 + Jy**2 + Jz**2)**(order/2)
    for r in result[0]["M"]:
        M = np.array([run["M"][r][order] for run in result])
        fit = np.linalg.lstsq((terms/scale).T, M/scale, rcond=None)[0]
        for (b, d), c in zip(powers, fit):
            calculated[r, f"Jx{order-b-d} Jy{b} Jz{d}", order] = int(np.rint(c))

for row in reference:
    value = calculated[row["model"], row["observable"], int(row["power"])]
    residual = value - int(row["source"])
    row.update(actual=value, residual=residual,
               status="match" if residual == 0 else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree.",
      sum(c != 0 for c in calculated.values()), "calculated coefficients differ from zero.")
