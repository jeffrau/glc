"""Compare with Abdelshafy and Rigol, Phys. Rev. E 108, 034126 (2023), Figs. 6-8 and 13.

Energy, heat capacity and entropy per site with k_B = 1. The column "power" is the number of L
units (J0, J5, J9 and J10, for J_D = 0, 0.5, 0.9 and 1) or of squares in the largest clusters.
"wynn" is the inset of Fig. 13, order 2 of Wynn's resummation, Eq. (9). That is k = 4 in Eq. (8).

The paper's curves for nine and ten L do not follow from its strong embedding. They do if the
clusters around a missing spin are left out, column "excluding_holes".
"""
import csv
import json
import numpy as np

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

# ε_k(n) = ε_{k-2}(n+1) + 1/[ε_{k-1}(n+1) - ε_{k-1}(n)], starting from the sums for 1 to 5 squares.
energy = np.array(result["squares"]["energy"])
before, epsilon = np.zeros((6, energy.shape[1])), energy[1:]
for k in range(1, 5):
    before, epsilon = epsilon, before[1:len(epsilon)] + 1/np.diff(epsilon, axis=0)
wynn = epsilon[-1]

agree = {"stated": 0, "excluding_holes": 0}
for row in reference:
    name, n, T = row["model"], int(row["power"]), float(row["x"])
    if name in ("squares", "wynn"):
        at = result["squares"]["T"].index(T)
        calculated = wynn[at] if name == "wynn" else energy[n, at]
        excluding = calculated
    else:
        at = result[name]["T"].index(T)
        calculated = result[name]["strong"][row["observable"]][n][at]
        excluding = result[name]["no_hole"][row["observable"]][n][at]
        row["excluding_holes"] = excluding

    residual = calculated - float(row["source"])
    row.update(actual=calculated, residual=residual,
               status="match" if abs(residual) <= float(row["tolerance"]) else "mismatch")
    agree["stated"] += row["status"] == "match"
    agree["excluding_holes"] += abs(excluding - float(row["source"])) <= float(row["tolerance"])

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(agree["stated"], "of", len(reference), "agree")
print(agree["excluding_holes"], "agree if clusters around a missing spin are left out")
