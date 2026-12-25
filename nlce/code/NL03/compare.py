"""Compare with Rigol and Singh, Phys. Rev. B 76, 184403 (2007).

Per lattice site, S is the entropy, C the heat capacity and X the susceptibility, Eqs. (2),
(5) and (6). The column "power" is the number of triangles in the largest clusters.
"powder" is the average (2χ_x + χ_z)/3, and "parameter" is the vacancy concentration c in %.
"""
import csv
import json
import numpy as np

with open("result.json") as f:
    result = json.load(f)
with open("vacancies.json") as f:
    pieces = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

def diluted(quantity, n, c):
    """Average over vacancies, Eq. (7), summed through n triangles.

    A piece with s spins survives with probability (1 - c)^s times one factor of c for each
    vacancy that cuts it off. In place of the full clusters of k triangles take their total
    without vacancies, P_k - P_{k-1}, times (1 - c)^(2k+1), as if all had 2k + 1 spins.
    "weights" are the remaining terms at each order. They multiply the smaller pieces and
    correct for clusters with closed loops, which have fewer spins. For one triangle the two
    up and down triangles of a cell, minus their single spins, leave
        6c(1-c)² X(2 spins) - 12c(1-c)² X(1 spin).
    The file gives the coefficients of c⁰, c¹, c², ... per cell of three sites.
    """
    P = np.array(result["iso8"][quantity][:n + 1])
    increments = np.diff(P, axis=0, prepend=0)
    total = (1 - c)**(2*np.arange(n + 1) + 1) @ increments
    for name, piece in pieces.items():
        weight = sum(np.polynomial.Polynomial(a)(c)
                     for k, a in piece["weights"].items() if int(k) <= n)
        total += weight/3 * np.array(result["pieces"][name][quantity])
    return total

curves = {}
for row in reference:
    name, quantity, n = row["model"], row["channel"], int(row["power"])
    T = float(row["temperature"])
    at = result[name]["T"].index(T)
    if row["parameter"]:
        key = quantity, n, row["parameter"]
        if key not in curves:
            curves[key] = diluted(quantity, n, int(row["parameter"])/100)
        calculated = curves[key][at]
    elif quantity == "powder":
        along_z = result[name.replace("x6", "z8")]
        calculated = (2*result[name]["X"][n][at] + along_z["X"][n][along_z["T"].index(T)])/3
    else:
        calculated = result[name][quantity][n][at]

    residual = calculated - float(row["source"])
    row.update(actual=calculated, residual=residual,
               status="match" if abs(residual) <= float(row["tolerance"]) else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
