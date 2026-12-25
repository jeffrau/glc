"""Compare with Roldan, McCoy and Perk, Physica A 136, 255 (1986), Eqs. (2.5)-(2.10).

The paper prints the moments of <σᶻ_0(t) σᶻ_n(0)> ("bulk n") as polynomials with integer
coefficients m,
    M_2l(n) = Σ m Jxᵃ Jyᵇ Jzᶜ,  a + b + c = 2l.
The reference values are the printed expressions multiplied out. The calculated integers
come from a fit to the couplings in result.json, all with Jx = 1.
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
    powers = [(b, c) for b in range(order+1) for c in range(order-b+1)]
    terms = np.array([Jy**b * Jz**c for b, c in powers])
    # Divide by |J|^order to give strong and weak couplings the same weight.
    scale = (1 + Jy**2 + Jz**2)**(order/2)
    for n in range(6):
        M = np.array([run["M"][n][order] for run in result])
        fit = np.linalg.lstsq((terms/scale).T, M/scale, rcond=None)[0]
        for (b, c), m in zip(powers, fit):
            calculated[f"bulk {n}", f"Jx{order-b-c} Jy{b} Jz{c}", order] = int(np.rint(m))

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
      sum(m != 0 for m in calculated.values()), "calculated coefficients differ from zero.")
