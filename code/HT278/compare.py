"""Compare with Destri and de Vega, Nucl. Phys. B 438, 413 (1995), Eq. (6.5).

The free energy per site, with z = cos γ, is printed as
    f = -(ln 2)/β + J z - β [J² (1 + z²/2) + h²/2] + β² z (J³ + h²)
        - β³ [(1/4 + z²/6 - z⁴/12) J⁴ - J² h² - h⁴/12].
reference.csv has the coefficient of each product, such as J4_z2 for J⁴z². J_z_h2 and J2_z2_h2
are not in the paper. By dimensions, βⁿ comes with n + 1 powers of J and h. The printed z h² has
one too few. The rows z_h2 and J_z_h2 separate it from J z h² using J = 1 and 2.
"""
import csv
import json
from fractions import Fraction
import numpy as np

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

def fit(J, derivative, factorial):
    """Table with the coefficient of βⁿ zᵏ in row n and column k, for f = -(log Z)/β."""
    runs = [run for run in result if run["J"] == J]
    z = [run["z"] for run in runs]
    series = np.array([run[derivative] for run in runs])[:, 1:]  # Dividing by β shifts the powers.
    return -np.polynomial.polynomial.polyfit(z, series, 4).T / factorial

f0 = fit(1, "log Z", 1)                       # h⁰
f2, f2_J2 = fit(1, "d2", 2), fit(2, "d2", 2)  # h², at J = 1 and 2
f4 = fit(1, "d4", 24)                         # h⁴

coefficients = {
    "J2": f0[1, 0], "J2_z2": f0[1, 2], "h2": f2[1, 0],
    # A term a z h² + b J z h² is a + b at J = 1 and a + 2b at J = 2.
    "J3_z": f0[2, 1], "z_h2": 2*f2[2, 1] - f2_J2[2, 1], "J_z_h2": f2_J2[2, 1] - f2[2, 1],
    "J4": f0[3, 0], "J4_z2": f0[3, 2], "J4_z4": f0[3, 4],
    "J2_h2": f2[3, 0], "J2_z2_h2": f2[3, 2], "h4": f4[3, 0],
}

for row in reference:
    # The coefficients are simple fractions. Rounding to one removes the error of the fit.
    calculated = Fraction(coefficients[row["observable"]]).limit_denominator(1000)
    residual = calculated - Fraction(row["source"])
    row.update(actual=calculated, residual=residual, status="match" if residual == 0 else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
