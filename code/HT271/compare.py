"""Compare with Honecker and Läuchli, Phys. Rev. B 63, 174407 (2001).

Eqs. (2.2) and (2.3) give χ_red and c_v/k_B per spin. A row with model "uvw" and power n has the
coefficient of J1^u J2^v J3^w βⁿ, which is zero if the paper has no such term.
Fig. 2 shows 10³ k_B χ_red (1/K) against T (K). The curves are the series through β¹³ (f2raw)
and the Padé approximants [7,6], [6,6] and [6,5] of χ_red in β. The tolerance is half the width of a
line.
"""
import csv
import json
from fractions import Fraction
import numpy as np
import glc

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

# Solve for the coefficients of J2^v J3^w at J1 = 1. One row for each term, one column for each
# power of β. The power u of J1 follows from n, because βⁿ comes with n - 1 exchanges in χ and with
# n in c_v.
grid = result["grid"]
terms = [(v, w) for v in range(5) for w in range(5 - v)]
powers = [[run["J2"]**v * run["J3"]**w for v, w in terms] for run in grid]
coefficients = {"chi": np.linalg.solve(powers, [run["chi"] for run in grid]),
                "cv": np.linalg.solve(powers, [run["C"] for run in grid])}

chi = result["Fig. 2"]  # in 1/(20 K), because the energies are in units of 20 K

for row in reference:
    name, n = row["observable"], int(row["power"])
    if row["model"] == "fig2":
        beta = 20/float(row["x"])
        if name == "f2raw":
            value = np.polynomial.polynomial.polyval(beta, chi[:n+1])
        else:
            value = glc.pade(chi[:n+1], int(name[-2]), int(name[-1])).evaluate(beta)
        calculated = 1000*value/20
        residual = calculated - float(row["source"])
    else:
        u, v, w = map(int, row["model"])
        # The coefficients are simple fractions. Rounding to one removes the error of the solution.
        calculated = Fraction(coefficients[name][terms.index((v, w)), n]).limit_denominator(10_000)
        residual = calculated - Fraction(row["source"])
    row.update(actual=calculated, residual=residual,
               status="match" if abs(residual) <= float(row["tolerance"]) else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
