"""Compare with Batchelor et al., Phys. Rev. Lett. 91, 217202 (2003), Eq. (5) and Fig. 3.

Eq. (5) is the free energy per rung to second order in J∥/(γT),
    -f/T = ln(2B) + A (J∥/γT) + ... (J∥/γT)²,
where B, A and the second coefficient are functions of J⊥/T and μ_B g H/T. In reference.csv
they are evaluated at six settings, named "μ_B g H, T" in units of J⊥.

Fig. 3 is the zero-field susceptibility of Cu(Hp)Cl from the fifth-order free energy, with
J⊥ = 13.5 K, J∥ = 2.4 K, γ = 5 and g = 2.03. Its overall scale was chosen to match the experiment,
note [15], and is not given. Here the susceptibility is calculated per mole of Cu without any
adjustment. The two scales need not be the same, so these points are not graded.
"""
import csv
import json
import numpy as np
from numpy.polynomial import Chebyshev, Polynomial

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

def series(runs, quantity):
    """Coefficients of j⁰, j¹, j², ... at each temperature, for j = J∥/(γJ⊥)."""
    j = [run["j"] for run in runs]
    values = np.array([run[quantity] for run in runs])
    return [Chebyshev.fit(j, column, len(j)-1).convert(kind=Polynomial).coef for column in values.T]

calculated = {}
for h in [0, 0.75]:
    runs = [run for run in result["free energy"] if run["h"] == h]
    for T, coefficients in zip([0.5, 1, 2], series(runs, "log_partition")):
        for n in range(3):
            calculated[f"{h},{T}", n] = coefficients[n]*T**n  # powers of j/T instead of j

# The susceptibility, summed through fifth order at J∥/γ = 2.4/5 K.
figure = sorted((row for row in reference if row["model"] == "CuHpCl"), key=lambda row: float(row["x"]))
j = 2.4/5/13.5
chi = np.array([Polynomial(c[:6])(j) for c in series(result["Fig. 3"], "susceptibility")])
# In emu per mole of Cu, with two Cu spins on a rung, the susceptibility is
# (N_A μ_B²/k_B) g² chi/(2J⊥), where N_A μ_B²/k_B = 0.37515 emu K/mol.
molar = 0.37515*2.03**2/(2*13.5)*chi

for row, value in zip(figure, molar):
    row.update(actual=value, residual=value - float(row["source"]), status="ungraded")
for row in reference:
    if row["observable"] == "free":
        value = calculated[row["model"], int(row["power"])]
        residual = value - float(row["source"])
        row.update(actual=value, residual=residual,
                   status="match" if abs(residual) <= float(row["tolerance"]) else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
graded = [row for row in reference if row["status"] != "ungraded"]
print(sum(row["status"] == "match" for row in graded), "of", len(graded), "agree")
