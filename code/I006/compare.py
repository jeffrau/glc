"""Compare with Zheng and Oitmaa, Phys. Rev. B 63, 064425 (2001), Tables II, III and V.

The tables list, for sites a distance r apart, Eqs. (2) and (3),
    Cl = 4 <Sᶻ_0 Sᶻ_r>,  Ct = 2 <Sˣ_0 Sˣ_r + Sʸ_0 Sʸ_r> = 4 <Sʸ_0 Sʸ_r>,  C = Cl + 2 Ct.

Nearest neighbours come from the energy per site. With z neighbours,
    E = (z/2) [Cl/4 + λ Ct/2]  and  dE/dλ = (z/2) Ct/2  (Hellmann-Feynman),
so that at order n  Ct_n = 4 (n+1) E_{n+1} / z  and  Cl_n = 8 (1-n) E_n / z.
"""
import csv
import json
import numpy as np

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

Cl = {"chain_r4": 4*np.array(result["chain"]["z"])}
Ct = {"chain_r4": 4*np.array(result["chain"]["y"])}
for lattice, z in [("square", 4), ("sc", 6)]:
    # E is even in λ, so the order after the last one is zero.
    E = np.array(result[lattice]["energy"] + [0])
    n = np.arange(len(E) - 1)
    Cl["nearest_" + lattice] = 8*(1 - n)*E[:-1]/z
    Ct["nearest_" + lattice] = 4*(n + 1)*E[1:]/z
    for r in ["11", "20", "30", "40"]:
        # The rotated Sᶻ has the opposite sign on the other sublattice, where x + y is odd.
        sign = (-1)**(int(r[0]) + int(r[1]))
        Cl[f"corr_{lattice}_{r}"] = 4*sign*np.array(result[lattice]["z"][r])
        Ct[f"corr_{lattice}_{r}"] = 4*np.array(result[lattice]["y"][r])

for row in reference:
    model = row["model"].removesuffix("_Cl").removesuffix("_Ct")
    quantity, n = row["observable"].split()[0], int(row["power"])
    if quantity == "Cl":
        calculated = Cl[model][n]
    elif quantity == "Ct":
        calculated = Ct[model][n]
    else:
        calculated = Cl[model][n] + 2*Ct[model][n]
    residual = calculated - float(row["source"])
    row.update(actual=calculated, residual=residual,
               status="match" if abs(residual) <= float(row["tolerance"]) else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
