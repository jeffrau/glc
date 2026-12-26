"""Compare with Gu and Shen, Phys. Lett. A 251, 150 (1999).

1. Eqs. (A.1)-(A.4), the terms Z0, ..., Z3 of the partition function of L rungs in a field, for L = 10.
2. Eq. (12), the internal energy, and Eq. (15), the susceptibility per site. The text calls Eq. (12) the
   energy per site. It is the energy per rung, and Fig. 1 shows half of it.
3. The curves of Figs. 1-3 for J/J0 = 0.18 and 0.50, which are the sums through J³. The points in
   reference.csv were read from the scanned page. The allowance is 2.5 pixels, since the scan is skewed.
"""
import csv
import json
from math import cosh, exp, log

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    rows = list(csv.DictReader(f))

# 1. x is β = J0/T. c1, c2, c3 and c4 are e^{nβh} + e^{-nβh}.
def partition(x, h, L):
    q = exp(-x)
    c1, c2, c3, c4 = (2*cosh(n*x*h) for n in (1, 2, 3, 4))
    D = 1 + (1 + c1)*q
    s = c2 + 2*c1 + 6
    Z1 = -x/2*L*q**2*(c2 - 2)/D**2
    Z2 = (L/8*(3*x*(1 - q**2) + x**2*(2*q*(c1 + 1) + q**2*s))/D**2 + x**2/4*L*q**3*(c3 - c1)/D**3
          + x**2/8*L*(L - 3)*q**4*(c2 - 2)**2/D**4)
    Z3 = (-L*(x**3/48*q**2*(c2 - 8) + 3/8*x**2*q**2 - 3/16*x*(1 - q**2))/D**2
          - x**3/8*L*(q**2*(c2 - 2) + q**3*(c3 + c2 - c1 - 2))/D**3 - x**3/8*L*q**4*(c4 - 2)/D**4
          - L*(L - 3)/16*(c2 - 2)*(2*x**3*q**3*(c1 + 1) + x**3*q**4*s + 3*x**2*(q**2 - q**4))/D**4
          - x**3/8*L*(L - 4)*q**5*(c2 - 2)*(c3 - c1)/D**5 - x**3/48*L*(L**2 - 9*L + 20)*q**6*(c2 - 2)**3/D**6)
    return [L*(3*x/4 + log(D)), Z1, Z2, Z3]      # log Z0, then Z1/Z0, Z2/Z0 and Z3/Z0

# 2. The coefficients of J^n
def energy(x):
    q = exp(-x)
    D = 1 + 3*q
    return [-3/4 + 3*q/D, 0,
            -3/8*(1 - q**2)/D**2 - (3/2*x - 3/4*x**2)*q/D**2 - (15/4*x - 3*x**2)*q**2/D**2
            - 9/4*x*q/D**3 - 9/2*x**2*q**2/D**3 + (9/4*x - 9*x**2)*q**3/D**3,
            -3/16*(1 - q**2)/D**2 - (-3/8*x + 9/8*x**2 - 1/4*x**3)*q**2/D**2 - 9/8*x*q/D**3
            + (9/8*x + 9/4*x**2 - 3/4*x**3)*q**3/D**3]

def susceptibility(x):
    q = exp(-x)
    D = 1 + 3*q
    return [x*q/D, -2*x**2*q**2/D**2,
            x**3/4*q/D**2 + 3/4*x**3*q**2/D**2 - 3/4*x**2*q/D**3 - 3/2*x**3*q**2/D**3 + (3/4*x**2 - x**3)*q**3/D**3,
            -x**4/12*q**2/D**2 - 3/8*x**2*q/D**3 - x**4/2*q**2/D**3
            + (3/8*x**2 + 3/4*x**3 - 7/4*x**4)*q**3/D**3 + 9/4*x**3*q**2/D**4 + 9/2*x**4*q**3/D**4
            - (9/4*x**3 - 7*x**4)*q**4/D**4]

formulas = []
def add(model, observable, printed, calculated):
    for n in range(4):
        formulas.append(dict(model=model, observable=observable, power=n, x="", source=f"{printed[n]:.13g}",
                             tolerance=f"{1e-10*max(1, abs(printed[n])):.1e}", actual=calculated[n]))

L = 10
for i, T in enumerate(result["formula temperatures"]):
    for h, table in result["log Z"].items():
        # Z/Z0 = exp(L Σ_n a_n J^n), where a_n is log Z per rung.
        a0, a1, a2, a3 = (L*row[i] for row in table)
        add(f"T = {T}, h = {h}", "Z", partition(1/T, float(h), L),
            [a0, a1, a2 + a1**2/2, a3 + a1*a2 + a1**3/6])
for T in result["formula temperatures"]:
    i = result["temperatures"].index(T)
    add(f"T = {T}", "E", energy(1/T), [row[i] for row in result["energy"]])
    add(f"T = {T}", "χ", susceptibility(1/T), [row[i] for row in result["χ"]])

# 3. The sums through J³, per site
curves = []
for row in rows:
    i, J = result["temperatures"].index(float(row["x"])), float(row["curve"])
    table = {"Fig. 1": result["energy"], "Fig. 2": result["C"], "Fig. 3": result["χ"]}[row["figure"]]
    total = sum(table[n][i]*J**n for n in range(4))
    curves.append(dict(model="ladder", observable=f"{row['figure']}, {row['curve']}", power=3, x=row["x"], source=row["source"],
                       tolerance=row["tolerance"], actual=total/2 if row["figure"] == "Fig. 1" else total))

comparison = formulas + curves
for row in comparison:
    row["residual"] = row["actual"] - float(row["source"])
    row["status"] = "match" if abs(row["residual"]) <= float(row["tolerance"]) else "mismatch"
with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, comparison[0])
    writer.writeheader()
    writer.writerows(comparison)
print(sum(row["status"] == "match" for row in comparison), "of", len(comparison), "agree")
