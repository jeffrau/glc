"""Compare with Gómez Albarracín, Arlego and Rosales, Phys. Rev. B 90, 174403 (2014), Eqs. (16)-(18).

The energies relative to the plateau are
    w₁, w₅ = C0₋ + C1 cos k + C2₋ cos 2k,    w₄, w₈ = C0₊ + C1 cos k + C2₊ cos 2k,
    C0± = ±h_eff - Jzz,    C1 = Jxy,    C2± = Kxy ± Jxyz/2.
The paper gives h_eff, Jzz, Jxy, Kxy and Jxyz to second order in J1 and J2, in Eq. (10) around the
field h01 = J0 (w₁ and w₄, models "h1") and in Eq. (11) around h02 = 2 J0 (w₅ and w₈, models "h2").
reference.csv holds the coefficients that follow. "J10 cos1" at power 2 is the coefficient of J1² in
C1, "J01" stands for powers of J2 and "J11" for J1 J2. The zeroth order, ±(h - h01) or ±(h - h02),
is not compared.
"""
import csv
import json
from fractions import Fraction
import numpy as np

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

C = {}
for model, hopping in result.items():
    # w(k) = t_0 + 2 t_1 cos k + 2 t_2 cos 2k, with t_r the amplitude to move by r plaquettes.
    w = {direction: np.array([[1], [2], [2]])*t for direction, t in hopping.items()}
    C[model, "J10"], C[model, "J01"] = w["J1"], w["J2"]
    C[model, "J11"] = w["J1=J2"] - w["J1"] - w["J2"]

for row in reference:
    coupling, harmonic = row["observable"].split()
    calculated = C[row["model"], coupling][int(harmonic.removeprefix("cos")), int(row["power"])]
    residual = calculated - float(Fraction(row["source"]))
    row.update(actual=calculated, residual=residual,
               status="match" if abs(residual) <= float(row["tolerance"]) else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
