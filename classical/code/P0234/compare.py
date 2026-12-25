"""Compare with Hunter et al., J. Magn. Magn. Mater. 140–144, 1513 (1995), Table 1.

The table gives the coefficients of kT χ = Σ_n b_n (J/kT)ⁿ as polynomials in
X = S(S+1) for the B sites and Y = S'(S'+1) for the A sites.
In reference.csv "spin21" is the coefficient of X²Y in b_n, and so on, for n = 1 to 4.

b₁ and b₂ agree. The printed b₃ equals the calculated one if the graph with three bonds between one pair of
spins is counted 440 times instead of 8. In the printed b₄, -268832X² and -1422Y appear to be misprints of
-26832X² and +1422Y. The cause of its other three differences, in X³Y², X²Y³ and X²Y², is unknown.
"""
import csv
import json
from fractions import Fraction
import numpy as np

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

# Each bond puts one spin operator on each sublattice and the field adds two more. For n = 1 to 4
# a sublattice then has between one and six. The average of 2k operators on one site is a polynomial
# of degree k in X (or Y) without a constant term, so b_n is a sum of XʳYˢ with r and s from 1 to 3.
# Nine pairs of spins fix the nine coefficients.
powers = [(r, s) for r in (1, 2, 3) for s in (1, 2, 3)]
X = np.array([run["S_B"]*(run["S_B"] + 1) for run in result])
Y = np.array([run["S_A"]*(run["S_A"] + 1) for run in result])
monomials = np.column_stack([X**r * Y**s for r, s in powers])
b = np.linalg.solve(monomials, [run["T chi"] for run in result])  # b[k, n] goes with powers[k]

for row in reference:
    r, s = row["model"].removeprefix("spin")
    calculated = b[powers.index((int(r), int(s))), int(row["power"])]
    residual = calculated - float(Fraction(row["source"]))
    row.update(actual=calculated, residual=residual,
               status="match" if abs(residual) <= float(row["tolerance"]) else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
