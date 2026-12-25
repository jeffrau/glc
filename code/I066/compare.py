"""Compare with Sizanov and Syromyatnikov, Phys. Rev. B 84, 054445 (2011).

1. Eqs. (36) and (37), the excitation energy and ground-state energy for any lattice and any
   integer S. They contain c1 = √(S(S+1)), c2 = c1 - √((S-1)(S+2)/2) and J_p = Σ_r J_r cos(p·r).
2. The curves that the authors draw for S = 1 on the square lattice. Fig. 4 has the excitation
   energy at D = 6J and 10J, Fig. 5 the gap at (π,π) at second and third order, and Fig. 6 the
   ground-state energy. The points in reference.csv were taken from the PDF drawing.
"""
import csv
import json
import math
import numpy as np

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    rows = list(csv.DictReader(f))

# 1. The equations with D = 1, for J = 1 between the z nearest neighbours of a site. Then
#      (1/N) Σ_k J_k² = z,   (1/N²) Σ_kq J_k J_q J_{k+q} = z   and   (1/N) Σ_k J_k J_{k-p} = J_p.
#    The sum over q of J_p J_k J_{q-k+p} in Eq. (36) is zero as printed, since J_{r=0} = 0.
def ground(S, z):
    c1 = math.sqrt(S*(S + 1))
    return [0, 0, -c1**4/8*z, -c1**4/16*z]

def excited(S, z, Jp):
    c1 = math.sqrt(S*(S + 1))
    c2 = c1 - math.sqrt((S - 1)*(S + 2)/2)
    return [1 + 0*Jp,
            c1**2/2*Jp,
            (2*c1**4 + 4*c1*c2 - c1**2*c2**2)/8*z - c1**4/8*Jp**2,
            c1**2*(c1 + c2)**2/16*z - (4*c1**4 + 4*c1*c2 - c1**2*c2**2)/8*Jp*z
            - c1**4/8*Jp*Jp + c1**6/16*Jp**3]

equations = []
def add(model, observable, power, printed, calculated):
    equations.append(dict(model=model, observable=observable, power=power, x="",
                          source=round(printed, 12), tolerance=1e-9, actual=calculated))

for model, S, z in [("chain S=1", 1, 2), ("chain S=2", 2, 2), ("triangular S=1", 1, 6)]:
    for n in (2, 3):
        add(model, "ground energy", n, ground(S, z)[n], result[model]["ground"][n])

# On the chain compare the coefficients of cos(lp).
p = 2*np.pi*np.array(result["chain"])[:, 0]
for model, S in [("chain S=1", 1), ("chain S=2", 2)]:
    printed = np.array(excited(S, 2, 2*np.cos(p)))
    calculated = np.array(result[model]["excited"]).T
    for n, harmonics in [(1, [1]), (2, [0, 2]), (3, [0, 1, 2, 3])]:
        for l in harmonics:
            weight = np.cos(l*p)*(2 if l else 1)/len(p)
            name = ["constant", "cos p", "cos 2p", "cos 3p"][l]
            add(model, name, n, printed[n] @ weight, calculated[n] @ weight)

# 2. Sum the series, energy/J = Σ_n e_n (D/J)^(1-n), to the order of each curve.
def series(coefficients, D, order):
    return sum(coefficients[n]*D**(1 - n) for n in range(order + 1))

square = result["square S=1"]
at = dict(zip(result["path"], square["excited"]))
for row in rows:
    x, order = float(row["x"]), int(row["power"])
    if row["observable"].startswith("path"):
        row["actual"] = series(at[x], {"path 6": 6, "path 10": 10}[row["observable"]], order)
    elif row["observable"].startswith("gap"):
        row["actual"] = series(at[2], x, order)
    else:
        row["actual"] = series(square["ground"], x, order)

comparison = equations + rows
for row in comparison:
    row["residual"] = row["actual"] - float(row["source"])
    row["status"] = "match" if abs(row["residual"]) <= float(row["tolerance"]) else "mismatch"

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, comparison[0])
    writer.writeheader()
    writer.writerows(comparison)
print(sum(row["status"] == "match" for row in comparison), "of", len(comparison), "agree")
