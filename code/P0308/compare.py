"""Compare with Gu, Yu and Shen, Phys. Rev. B 60, 3009 (1999).

1. Eq. (6), the free energy per spin, with the numbers C1, ..., C6 of the ladder and the bilayer.
   In a field the J³ term of the bilayer disagrees. The printed value lacks β² m⁴/4, where m is the
   magnetization of a dimer at J = 0. This belongs to a dimer with three of its four neighbours. A
   rung of the ladder has only two neighbours, so there the term does not exist. The last comparison
   adds it.
2. The curves of Figs. 1-4, which are the sums through J³ for J/J0 = 0.18 (ladder) and 0.08 (bilayer).
   The points in reference.csv were read from the images in the PDF. The allowance is 1.5 pixels.
"""
import csv
import json
from math import cosh, exp, log, sinh

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    rows = list(csv.DictReader(f))

# 1. x is β = J0/T. c1, c2, c3 and c4 are e^{nβh} + e^{-nβh}.
C = {"ladder": [1, 1, 3/2, 1, 4, 10/3], "bilayer": [2, 6, 7, 18, 60, 116/3]}
def free_energy(lattice, x, h):
    C1, C2, C3, C4, C5, C6 = C[lattice]
    q = exp(-x)
    c1, c2, c3, c4 = (2*cosh(n*x*h) for n in (1, 2, 3, 4))
    D = 1 + (1 + c1)*q
    s = c2 + 2*c1 + 6
    return [-3/8 - log(D)/(2*x),
            q**2/4*(c2 - 2)*C1/D**2,
            (-3/16*(1 - q**2) - x/8*q*(c1 + 1) - x/16*q**2*s)*C1/D**2
            - x/8*q**3*(c3 - c1)*C2/D**3 + x/8*q**4*(c2 - 2)**2*C3/D**4,
            (-3/32*(1 - q**2) + 3/16*x*q**2 + x**2/96*q**2*(c2 - 8))*C1/D**2
            + x**2/16*(q**2*(c2 - 2) + q**3*(c2 - 2)*(c1 + 1))*C2/D**3
            - (3/16*x*(q**2 - q**4) + x**2/8*q**3*(c1 + 1) + x**2/16*q**4*s)*(c2 - 2)*C3/D**4
            + x**2/16*q**4*(c4 - 2)*C4/D**4 - x**2/16*q**5*(c2 - 2)*(c3 - c1)*C5/D**5
            + x**2/16*q**6*(c2 - 2)**3*C6/D**6]

comparison = []
def add(model, observable, power, printed, calculated):
    comparison.append(dict(model=model, observable=observable, power=power, x="", source=f"{printed:.13g}",
                           tolerance=f"{1e-10*max(1, abs(printed)):.1e}", actual=calculated))

for lattice, fields in result["free energy"].items():
    for h, table in fields.items():
        for i, T in enumerate(result["formula temperatures"]):
            for n, printed in enumerate(free_energy(lattice, 1/T, float(h))):
                add(f"{lattice}, h = {h}, T = {T}", "F", n, printed, table[n][i])
for h, table in result["free energy"]["bilayer"].items():
    for i, T in enumerate(result["formula temperatures"]):
        m = 2*sinh(float(h)/T)/(exp(1/T) + 1 + 2*cosh(float(h)/T))
        add(f"bilayer, h = {h}, T = {T}", "F + β²m⁴/4", 3,
            free_energy("bilayer", 1/T, float(h))[3] + m**4/T**2/4, table[3][i])

# 2. The sums through J³. Fig. 1 is in emu/mol, with N_A μ_B²/k_B = 0.375048 emu K/mol, and Fig. 3
#    in J/(K mol), with the gas constant 8.314463 J/(K mol).
axis = {"Fig. 2": "reduced temperatures", "Fig. 3": "temperatures", "Fig. 4": "reduced temperatures"}
unit = {"Fig. 1": 2.04**2*0.375048/13.26, "Fig. 2": 1, "Fig. 3": 8.314463, "Fig. 4": 1}
for row in rows:
    figure, curve, x = row["figure"], row["curve"], float(row["x"])
    if figure == "Fig. 1":
        coefficients = [c[0] for c in result[figure][curve][result["fields"].index(x)]]
    else:
        coefficients = [c[result[axis[figure]].index(x)] for c in result[figure][curve]]
    J = 0.08 if figure == "Fig. 4" else 0.18
    comparison.append(dict(model="bilayer" if figure == "Fig. 4" else "ladder", observable=f"{figure}, {curve}", power=3,
                           x=row["x"], source=row["source"], tolerance=row["tolerance"],
                           actual=unit[figure]*sum(c*J**n for n, c in enumerate(coefficients))))

for row in comparison:
    row["residual"] = row["actual"] - float(row["source"])
    row["status"] = "match" if abs(row["residual"]) <= float(row["tolerance"]) else "mismatch"
with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, comparison[0])
    writer.writeheader()
    writer.writerows(comparison)
print(sum(row["status"] == "match" for row in comparison), "of", len(comparison), "agree")
