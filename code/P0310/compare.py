"""Compare with Tsuboi, J. Phys. A 36, 1493 (2003).

1. The free energy per site is f = J - T [ln Q1 + Σ_n c_n (J/T)^n]. The coefficients c_1, c_2 and c_3
   (c^(1)_{n,0} in Sec. 5) are given in terms of Q_k, the sum of all products of k different e^{μ_a/T}.
   They are compared for n = 2, 3 and 4 states.
2. Fig. 4, the specific heat of sl(3) through order 8. The points in reference.csv are the vertices of
   the curves in the PDF drawing, without those cut off by the frame. The allowance is half the width
   of the line.
"""
import csv
import json
from itertools import combinations
from math import exp, log, prod

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    rows = list(csv.DictReader(f))

formulas = []
for potentials, table in zip(result["potentials"], result["log Z"]):
    for i, T in enumerate(result["temperatures"]):
        Q1, Q2, Q3, Q4 = (sum(prod(c) for c in combinations([exp(mu/T) for mu in potentials], k)) for k in (1, 2, 3, 4))
        printed = [log(Q1),
                   2*Q2/Q1**2,
                   3*Q2/Q1**2 - 6*Q2**2/Q1**4 + 3*Q3/Q1**3,
                   10*Q2/(3*Q1**2) - 18*Q2**2/Q1**4 + 80*Q2**3/(3*Q1**6) + 8*Q3/Q1**3 - 24*Q2*Q3/Q1**5 + 4*Q4/Q1**4]
        for n in range(4):
            # log Z = -f/T, and J = 1. The J in f moves to first order.
            calculated = table[n][i]*T**n + (n == 1)
            formulas.append(dict(model=f"sl({len(potentials)}), T = {T}", observable="ln Q₁" if n == 0 else "c", power=n, x="",
                                 source=f"{printed[n]:.13g}", tolerance=1e-11, actual=calculated))

curves = []
for row in rows:
    curves.append(dict(model="sl(3)", observable=row["curve"], power=8, x=row["x"], source=row["source"],
                       tolerance=row["tolerance"], actual=result["specific heat"][row["curve"]][row["x"]]))

comparison = formulas + curves
for row in comparison:
    row["residual"] = row["actual"] - float(row["source"])
    row["status"] = "match" if abs(row["residual"]) <= float(row["tolerance"]) else "mismatch"
with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, comparison[0])
    writer.writeheader()
    writer.writerows(comparison)
print(sum(row["status"] == "match" for row in comparison), "of", len(comparison), "agree")
