"""Compare with Marquard, Proc. Phys. Soc. 92, 650 (1967), Appendix, p. 663.

The paper expands the inverse susceptibility and the specific heat, Eqs. (3) and (7),
    N g² μ² S(S+1) / (3 k_B T χ) = 1 + Σ_n B_n βⁿ,   C_M/R = Σ_n C_n βⁿ,
and gives the terms of B_n and C_n that are linear (1) and quadratic (2) in D. With X = S(S+1)
    B_1(1) = -D (4X-3)/15,                B_2(1) = 0,   B_2(2) = D² (4X-3)(12X+11)/1050,
    B_3(1) = D X (4X-3)(8X+5)/675 Σ_j J_ij²,
    C_2(1) = 0,   C_2(2) = D² X (4X-3)/45,   C_3(1) = 0.
For the chain Σ_j J_ij² = 2. B_2(1) = 0 follows from the general formula on that page, which
contains only the off-diagonal exchange between z and the other axes. The paper does not give
C_3(2). It vanishes because every trace in it has a site with an odd number of spin operators.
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

def powers_of_D(lattice, S):
    """B and C as arrays with [power of D, power of β]."""
    runs = [run for run in result if (run["lattice"], run["S"]) == (lattice, S)]
    # χ begins at β¹, so chi[1:] is Tχ.
    B = [glc.Series([3*x/(S*(S+1)) for x in run["chi"][1:]]).reciprocal().coefficients
         for run in runs]
    C = [run["C"] for run in runs]
    D = [run["D"] for run in runs]
    return {"B": np.polynomial.polynomial.polyfit(D, B, len(D)-1),
            "C": np.polynomial.polynomial.polyfit(D, C, len(D)-1)}

for row in reference:
    coefficients = powers_of_D("chain", float(row["model"]))
    symbol, power_of_D = row["observable"]  # for example B2
    calculated = coefficients[symbol][int(power_of_D), int(row["power"])]
    residual = calculated - float(Fraction(row["source"]))
    row.update(actual=calculated, residual=residual,
               status="match" if abs(residual) <= float(row["tolerance"]) else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")

# B_3(1) at S = 1. The paper's formula gives 14/45 for each neighbour. With 8X+9 in place of
# 8X+5 it would agree with the chain for all three spins above 1/2.
print("B_3(1) per neighbour:", powers_of_D("chain", 1)["B"][1, 3]/2, "in the chain,",
      powers_of_D("pair", 1)["B"][1, 3], "for two spins,", 14/45, "in the paper")
