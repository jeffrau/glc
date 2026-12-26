"""Compare with Rauchwarger, Jafarey and Wang, Phys. Rev. B 19, 2712 (1979).

With C = C0 + C2 + C3 + C4 the susceptibility per ion is k_B T χ = C/(1 - 2βJ(0)C), Eqs. (39)-(43),
and
    C2 = b21 R21,   C3 = b31 R31 + b32 R32,   C4 = b41 R41 + b42 R42 + b43 R43 + b44 R21²
times powers of βJ(0), Eqs. (30)-(38). J(0) = Σ_j J_ij and the R are sums over neighbours.

1. Table I gives b21, b31 and b32 as Σ_mn c_mn (βΔ)^-m e^{-nβΔ}/(1 + 3e^{-βΔ})^k with k = 3, 4 and 4.
   It is evaluated here at the βΔ of Table II. The allowance is the rounding of the coefficients.
2. Table II gives b41, ..., b44. The allowance is half a unit in the last digit.
3. The J^z J^z part of b32 alone. The printed b32 is larger than the calculated one by this amount.
"""
import csv
import json
from math import exp
import numpy as np

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))
beta = np.array(result["beta"])

# The coefficients of [βJ(0)]^n in k_B T χ, and from them C2, C3 and C4
def irreducible(chi, z):
    a = [np.array(row)/beta/(beta*z)**n for n, row in enumerate(chi)]
    C0 = a[0]
    C2 = a[2] - 4*C0**3
    C3 = a[3] - 8*C0**4 - 4*C0*C2
    C4 = a[4] - 16*C0**5 - 12*C0**2*C2 - 4*C0*C3 if len(a) > 4 else None
    return C2, C3, C4

# The lattice sums of each cluster, with A_ij = 1 on its bonds and z neighbours per ion
R, C = {}, {}
for name, bonds in result["clusters"].items():
    A = np.zeros((4, 4))
    for i, j in bonds:
        A[i, j] = A[j, i] = 1
    z = A[0].sum()
    walks = lambda n: np.linalg.matrix_power(A, n)[0, 0]
    R[name] = dict(R21=z/z**2, R31=walks(3)/z**3, R32=z/z**3, R41=walks(4)/z**4, R42=walks(3)/z**4, R43=z/z**4)
    C[name] = irreducible(result["χ"][name], z)

b = {"b21": C["pair"][0]/R["pair"]["R21"]}
b["b31"], b["b32"] = np.linalg.solve([[R[k]["R31"], R[k]["R32"]] for k in ("pair", "triangle")],
                                     [C[k][1] for k in ("pair", "triangle")])
b["b41"], b["b42"], b["b43"], b["b44"] = np.linalg.solve(
    [[r["R41"], r["R42"], r["R43"], r["R21"]**2] for r in R.values()], [c[2] for c in C.values()])
b32_zz = irreducible(result["χ, Jz Jz only"], 1)[1]

def half_unit(text):
    """Half a unit in the last printed digit"""
    return 0.5*10.0**-len(text.split(".")[1]) if "." in text else 0

comparison = []
subscript = str.maketrans("1234", "₁₂₃₄")
def add(name, x, power, source, tolerance, actual):
    comparison.append(dict(model=f"βΔ = {x:g}", observable=name, power=power, source=source, tolerance=tolerance,
                           actual=actual, residual=actual - float(source),
                           status="match" if abs(actual - float(source)) <= float(tolerance) else "mismatch"))

for function, power, k in [("b21", 2, 3), ("b31", 3, 4), ("b32", 3, 4)]:
    table = [row for row in reference if row["function"] == function]
    for i, x in enumerate(beta):
        weight = [x**-int(row["m"])*exp(-x*int(row["n"]))/(1 + 3*exp(-x))**k for row in table]
        printed = sum(w*float(row["source"]) for w, row in zip(weight, table))
        allowed = sum(w*half_unit(row["source"]) for w, row in zip(weight, table))
        digits = max(0, 2 - int(np.floor(np.log10(allowed))))
        add(function.translate(subscript), x, power, f"{printed:.{digits}f}", f"{allowed:.2g}", b[function][i])
        if function == "b32":
            add("b₃₂ + its JᶻJᶻ part", x, power, f"{printed:.{digits}f}", f"{allowed:.2g}",
                b[function][i] + b32_zz[i])
for row in reference:
    if row["table"] == "Table II":
        i = result["beta"].index(float(row["beta"]))
        digits, exponent = row["source"].split("e")
        add(row["function"].translate(subscript), beta[i], 4, row["source"], f"{half_unit(digits)*10**int(exponent):g}",
            b[row["function"]][i])

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, comparison[0])
    writer.writeheader()
    writer.writerows(comparison)
print(sum(row["status"] == "match" for row in comparison), "of", len(comparison), "agree")
