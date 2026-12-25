"""Compare with Arai and Goodman, Phys. Rev. 155, 514 (1967), Tables I to III.

In powers of x = 1 - γ, with E_0 the energy of the Néel state, Eqs. (7.1) and (7.7) are
    E = E_0 [1 + c_1 x² + c_2 x⁴ + ...]                    for the energy,
    ξ = 1 - (ε_0/2) [-∂c_1/∂ε_0 x² - ∂c_2/∂ε_0 x⁴ - ...]   for the staggered moment over j.
The column "power" is the power of x, and "observable" is one of
  C            c_1 or c_2. Table I has j_A = j_B. For j_A ≠ j_B the reference is Eqs. (7.2)–(7.4),
               evaluated at the two spins.
  C_d0_as_d6   the same for c_2 with j_A ≠ j_B on lattices with four-bond loops. There Eq. (7.2b)
               contains d_0, which the paper does not define. The reference takes d_0 = d_6, which
               is inferred: it reproduces Table I for j_A = j_B.
  d            -(ε_0/2) ∂c_i/∂ε_0, Table III, with j_A = j_B
  sum          1 + c_1 + c_2, the energy over E_0 at γ = 0 for j = 1/2, Table II
"""
import csv
import json
from fractions import Fraction

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

for row in reference:
    energy = result[row["model"]]["energy"]
    moment = result[row["model"]]["moment"]
    n = int(row["power"])
    if row["observable"] == "sum":
        calculated = sum(energy[:n+1]) / energy[0]
    elif row["observable"] == "d":
        calculated = -moment[n] / moment[0]
    else:
        calculated = energy[n] / energy[0]

    residual = calculated - float(Fraction(row["source"]))
    row.update(actual=calculated, residual=residual,
               status="match" if abs(residual) <= float(row["tolerance"]) else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
