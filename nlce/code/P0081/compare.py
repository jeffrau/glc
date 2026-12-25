"""Compare with Sumeet, Hörmann and Schmidt, Phys. Rev. B 110, 155128 (2024).

The figures show how far the energy per site e_N from chains of up to N sites is from the
exact energy of the infinite chain,
    ΔE/E_ref = e_N/e_exact - 1,
against J/h in Fig. 5 (solid lines) and against N at J/h = 1 in Fig. 6 (NLCE+ED). The axis is
logarithmic and the difference is negative, so its magnitude is compared.

In Fig. 6 the marker at N = 14 disagrees with the calculated 0.000526. It lies at 0.000592(36),
where the value for 13 sites, 0.000610, would fit.
"""
import csv
import json
import numpy as np

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

def exact_energy(x):
    """Minus the mean of √(1 + x² - 2x cos k) over 0 < k < π, with x = J/h."""
    if x == 1:
        return -4/np.pi
    k = np.pi*(np.arange(4096) + 0.5)/4096
    return -np.mean(np.sqrt(1 + x*x - 2*x*np.cos(k)))

for row in reference:
    N = int(row["power"])
    if row["model"] == "critical":  # Fig. 6
        energy, exact = result["critical"][N-1], exact_energy(1)
    else:
        energy, exact = result[row["x"]][N-1], exact_energy(float(row["x"]))
    calculated = abs(energy/exact - 1)
    residual = calculated - float(row["source"])
    row.update(actual=calculated, residual=residual,
               status="match" if abs(residual) <= float(row["tolerance"]) else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
