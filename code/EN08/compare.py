"""Compare with Figs. 4-8 of Sherman et al., Phys. Rev. E 93, 022128 (2016).

The negativity per cut from clusters of up to L sites is either the sum S_L (bare) or an Euler
average of S_3, ..., S_L,
    Σ_i C(k,i) S_{3+i} / 2^k,  k = L - 3,
which is the paper's Euler summation from the fourth term on. In Figs. 4 and 5 the
horizontal axis x is L. In Figs. 6 and 7 it is β, in Fig. 8 it is J, and "power" is L.
"""
import csv
import json
import numpy as np
import glc

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

for row in reference:
    if row["model"] == "Square Ising":  # Fig. 8
        calculated = result["Square Ising"][str(float(row["x"]))][row["power"]]
    else:
        run = result[row["model"]]
        if "β=" in row["observable"]:  # Figs. 4 and 5
            beta, L = float(row["observable"].split("=")[1]), int(row["x"])
        else:
            beta, L = float(row["x"]), int(row["power"])
        at = run["betas"].index(beta)
        S = {int(n): values[at] for n, values in run["negativity"].items()}
        calculated = S[L]
        if "Euler" in row["observable"] and L > 3:
            steps = np.diff([S[n] for n in range(3, L+1)], prepend=0).tolist()
            calculated = glc.euler(increments=steps, start=1)

    residual = calculated - float(row["source"])
    row.update(actual=calculated, residual=residual,
               status="match" if abs(residual) <= float(row["tolerance"]) else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
