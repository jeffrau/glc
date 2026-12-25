"""Compare with Reeve, J. Phys. C 9, 2575 (1976), Tables A1 and A2.

The tables print b_l and a_l, the coefficients of the fluctuation per lattice site in powers of
the activity z and of the density n of spins, Eqs. (A.1) and (A.2). Compared for l = 2 and 3:
    Y = 2z + Σ_l b_l zˡ = n + Σ_l a_l nˡ.
They come from the polynomials through the ten calculated points of Y/z against z and Y/n against n.

The paper's digits are those of K = 0.221/t rounded to four decimals, except at t = 0.4, where
they are those of K = 0.5743 and not 0.5525. The calculation keeps K = 0.221/t. Table A2 prints
a_2 = 0.48310 at t = 0.3, probably for 4.8310.
"""
import csv
import json
import numpy as np

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

coefficients = {}
for t, run in result.items():
    z, n, Y = np.array(run["z"]), np.array(run["n"]), np.array(run["Y"])
    coefficients[float(t)] = {"b": np.polynomial.polynomial.polyfit(z, Y/z, 9),  # 2, b_2, b_3, ...
                              "a": np.polynomial.polynomial.polyfit(n, Y/n, 9)}  # 1, a_2, a_3, ...

for row in reference:
    t = int(row["model"])/10
    calculated = float(coefficients[t][row["observable"]][int(row["power"]) - 1])
    residual = calculated - float(row["source"])
    row.update(actual=calculated, residual=residual,
               status="match" if abs(residual) <= float(row["tolerance"]) else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
