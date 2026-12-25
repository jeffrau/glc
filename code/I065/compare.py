"""Compare with Psaroudaki et al., Phys. Rev. B 85, 014412 (2012), Eqs. (9) and (23).

Energies in units of D, with h = gμ_B H/D = 3.5 and j = J/D.
Eq. (9), the lower edge of the band of transitions from a magnon to the single-ion bound state:
    ω_F = E(0) - ε(0) = h + 1 - 4 (jx + jy + jz) + 2 (jx² + jy² + jz²) + jx³ + jy³ + jz³
    J_abc is the coefficient of jx^a jy^b jz^c. The mixed terms are zero.
Eq. (23), the bound state on a single chain:
    E(k) = 2h - 4j + (2j² + j³) cos²(k/2),  cos²(k/2) = (1 + cos k)/2
    energy_l is the coefficient of cos(lk). The terms with l = 2 and 3 are zero.
"""
import csv
import json
import numpy as np

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

series = {}

# Eq. (9). At each order, solve for the coefficients of all monomials of that degree.
jx, jy, jz = np.array([run["J"] for run in result["cubic"]]).T
omega_F = np.array([np.subtract(run["bound"], run["magnon"]) for run in result["cubic"]])
for n in range(4):
    monomials = [(a, b, n-a-b) for a in range(n+1) for b in range(n+1-a)]
    matrix = np.array([jx**a * jy**b * jz**c for a, b, c in monomials]).T
    coefficients = np.linalg.lstsq(matrix, omega_F[:, n])[0]
    for (a, b, c), value in zip(monomials, coefficients):
        series["DTN", f"J_{a}{b}{c}", n] = value

# Eq. (23). Average E(k) cos(lk) over the momenta. The mean of cos² is 1/2.
k = 2*np.pi*np.array([point["k/2π"] for point in result["chain"]])
E = np.array([point["bound"] for point in result["chain"]])
for l in range(4):
    average = np.cos(l*k) @ E / len(k)
    for n in range(4):
        series["chain", f"energy_{l}", n] = average[n] * (2 if l else 1)

for row in reference:
    calculated = series[row["model"], row["observable"], int(row["power"])]
    residual = calculated - float(row["source"])
    row.update(actual=calculated, residual=residual,
               status="match" if abs(residual) <= float(row["tolerance"]) else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
