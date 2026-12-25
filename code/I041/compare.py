"""Compare with Davis, Phys. Rev. 120, 789 (1960), Tables II-VI.

With x = 1 - a, energy and long-range order are, Eqs. (46) and (53),
    E = -2zJNS² [1 + C₁x² + C₂x⁴ + C₃x⁶],  ξ = 1 - [D₁x² + D₂x⁴ + D₃x⁶],
for 2N spins of length S. Tables II and V list C and D through seventh order of the molecular-field
expansion. Tables III and IV have the bracket of E for spin 1/2, and Table VI the seventh-order
corrections to E, ξ and the short-range order η.

Davis does not stop at seventh order everywhere. A longitudinal bond term can act any number
of times on the pair of spins flipped last, each time with a factor r = 1/(2zS). He sums
these repetitions to all orders, p. 797. His E_n is the nth order without the repetitions
of lower orders, times 1/(1-r).

Two errors in the paper:
- The x⁶ part of E₇, Eq. (44f). For R = S the coefficients 174, 66, -140, -58 and -52 should be
  192, 68, -146, -64 and -60. The tables follow the paper's formula, so about half of C₃ and
  D₃, and many of the values that depend on them, disagree.
- The heading of the last part of Table VI has a minus sign that its numbers do not have.
  They are corrections to η of Eq. (54). The comparison follows the heading.
"""
import csv
import json
import numpy as np

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

neighbours = {"chain": 2, "square": 4, "sc": 6, "bcc": 8}
powers = np.array([2, 4, 6])
x = np.array([1, 2, 3])
order = np.arange(2, 8)

series = {}
for model, energies in result.items():
    lattice, S = model.split("_")
    z, S = neighbours[lattice], float(S)
    r = 1/(2*z*S)
    # Orders 0 and 1 add up to the Néel energy, -zS²/2 per spin with 2J = 1.
    e = np.array(energies)[:, 2:] / (-z*S**2/2)
    # Coefficients of x², x⁴ and x⁶ (rows) in each order from 2 to 7 (columns).
    e = np.linalg.solve(x[:, None]**powers, e)
    # Take out the repetitions of the order before, then sum all repetitions.
    e[:, 1:] -= r*e[:, :-1]
    e /= 1 - r

    # ξ is the derivative of E with respect to the molecular field, Eq. (51). The field enters
    # E_n as 1/[ε^(n-2) (ε - 2J)] with 2J/ε = r.
    d = e * (order - 2 + 1/(1 - r))/2
    series[model] = {
        "C": e.sum(axis=1), "D": d.sum(axis=1),
        # Table VI, with (1-a) ∂/∂a xᵖ = -p xᵖ.
        "E7": e[:, -1], "D7": d[:, -1], "H7": (1 - powers)*e[:, -1],
    }

for row in reference:
    observable = row["observable"]
    if observable in ("C", "D"):
        calculated = series[row["model"]][observable][int(row["power"])//2 - 1]
    else:
        model, a = row["model"].rsplit("_", 1)
        terms = (1 - float(a))**powers
        if observable in ("III", "IV"):
            calculated = 1 + series[model]["C"] @ terms
        else:
            calculated = series[model][observable] @ terms
    calculated = float(calculated)

    residual = calculated - float(row["source"])
    row.update(actual=calculated, residual=residual,
               status="match" if abs(residual) <= float(row["tolerance"]) else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
