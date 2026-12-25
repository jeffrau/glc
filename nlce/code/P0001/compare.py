"""Compare with Rigol and Singh, Phys. Rev. Lett. 98, 207204 (2007), Figs. 3 and 5.

Uniform susceptibility with g μ_B = k_B = J = 1. The column "power" is the number of triangles
in the largest clusters, and "parameter" the hole concentration c in %.

The paper calls Eq. (2) the susceptibility per spin. With holes it is taken per lattice site
here, empty or not. This is inferred from Fig. 3. Per remaining spin the values would be larger
by a factor of 1/0.9, and no point of the curve for c = 10% would fit.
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

pure_T, pure = result["pure"]["T"], np.array(result["pure"]["X"])
diluted_T = result["pieces"]["T"]

def diluted(n, c):
    """Average over vacancies, Eq. (4), summed through n triangles.

    A piece with s spins survives with probability (1 - c)^s times one factor of c for each
    vacancy that cuts it off. In place of the full clusters of k triangles take their total
    without vacancies, P_k - P_{k-1}, times (1 - c)^(2k+1), as if all had 2k + 1 spins.
    "weights" are the remaining terms at each order. They multiply the smaller pieces and
    correct for clusters with closed loops, which have fewer spins. For one triangle the two
    up and down triangles of a cell, minus their single spins, leave
        6c(1-c)² X(2 spins) - 12c(1-c)² X(1 spin).
    The file gives the coefficients of c⁰, c¹, c², ... per cell of three sites.
    """
    P = pure[:n + 1, [pure_T.index(T) for T in diluted_T]]
    increments = np.diff(P, axis=0, prepend=0)
    total = (1 - c)**(2*np.arange(n + 1) + 1) @ increments
    for name, piece in pieces.items():
        weight = sum(np.polynomial.Polynomial(a)(c)
                     for k, a in piece["weights"].items() if int(k) <= n)
        total += weight/3 * np.array(result["pieces"]["X"][name])
    return total

curves = {}
for row in reference:
    n, T = int(row["power"]), float(row["temperature"])
    if row["parameter"]:
        key = n, row["parameter"]
        if key not in curves:
            curves[key] = diluted(n, int(row["parameter"])/100)
        calculated = curves[key][diluted_T.index(T)]
    else:
        calculated = pure[n, pure_T.index(T)]

    residual = calculated - float(row["source"])
    row.update(actual=calculated, residual=residual,
               status="match" if abs(residual) <= float(row["tolerance"]) else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
