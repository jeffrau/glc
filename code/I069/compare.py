"""Compare with Papanicolaou, Orendáčová and Orendáč, Phys. Rev. B 56, 8786 (1997).

Energies in units of D, with ρ = J/D and h = gμ_B H/D, which is 1.5 for the ferromagnet (FM) and
1.9 for the antiferromagnet (AFM). Third-order results for the single-ion bound state and its
distance from the magnon, Δ_k = E_k - ε_k:
  FM   E_k = 2h + 4ρ + (2ρ² - ρ³) cos²(k/2),     Δ_k = h + 1 + (4ρ + 2ρ² - ρ³) cos²(k/2)
  AFM  E_k = 2h - 4ρ + (2ρ² + ρ³) cos²(k/2),     Δ_k = h + 1 + (-4ρ + 2ρ² + ρ³) cos²(k/2)
from Eqs. (3.14) and (3.21), and from Eqs. (4.9) and (4.11) with h_c = 1 + 4ρ.
Since cos²(k/2) = (1 + cos k)/2, each power of ρ has a constant and a cos k term.
energy_l and transition_l are the coefficients of cos(lk) in E_k and Δ_k. Those with
l = 2 and 3 are zero.
"""
import csv
import json
import numpy as np

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

k = 2*np.pi*np.array(result["momenta"])
series = {}
for model in ["FM", "AFM"]:
    E = np.array(result[model]["bound"])  # rows are momenta, columns powers of ρ
    Delta = E - np.array(result[model]["magnon"])
    for name, energy in [("energy", E), ("transition", Delta)]:
        for l in range(4):
            # Average over the momenta. The mean of cos² is 1/2.
            series[model, f"{name}_{l}"] = np.cos(l*k) @ energy / len(k) * (2 if l else 1)

for row in reference:
    calculated = series[row["model"], row["observable"]][int(row["power"])]
    residual = calculated - float(row["source"])
    row.update(actual=calculated, residual=residual,
               status="match" if abs(residual) <= float(row["tolerance"]) else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
