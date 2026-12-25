"""Compare with Oitmaa and Zheng, Phys. Rev. B 54, 3022 (1996).

Eqs. (14)-(16). Near y = 1/2 the energy of band state <k> is, with η = y - 1/2,
    E = E(0) + η dE/dy + a x² + b x³ + ...
Setting E equal to the energy of the collinear state <∞> gives the crossing
    x = √(Aη) + Bη + ...,  A = 6 and B = 3 in the paper.
There the paper finds E = -1/4 - 5η/2 + O(η²), so the coefficient of η^(3/2) is zero.

Figs. 2 and 3. Energy and moment of the collinear state at x = 1 and y = 0.7. The paper
extrapolates with integrated differential approximants in δ = 1 - √(1 - x), Eq. (13),
after an Euler transformation "if needed", Eq. (10). It does not say which approximants
it used, so these two values are estimates and are not graded. Here the estimate is the
median over all accepted approximants, with and without the Euler transformation.
"""
import csv
import json
from fractions import Fraction
from math import sqrt
from statistics import median
import glc

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

values = {}

# The crossing of each band state with the collinear state.
crossing = {}
collinear = result["inf"]
for k in "1234":
    band = result[k]
    slope = band["dE/dy"] - collinear["dE/dy"]
    a, b = [band["E"][n] - collinear["E"][n] for n in (2, 3)]
    A = -slope/a       # terms in η
    B = -A*b/(2*a)     # terms in η^(3/2)
    crossing[k] = A, B
    values[k, "crossing A"] = A
    values[k, "crossing B"] = B
crossing["inf"] = crossing["1"]  # the collinear energy, along its crossing with the Néel state

# The energy along the crossing.
for k, (A, B) in crossing.items():
    _, _, a, b = result[k]["E"]
    values[k, "Ising energy"] = result[k]["E"][0]
    values[k, "energy eta"] = result[k]["dE/dy"] + A*a
    values[k, "energy eta^1.5"] = 2*sqrt(A)*B*a + A**1.5*b

# The two estimates at x = 1.
energy, moment = [glc.Series(result["stripe"][name]) for name in "EM"]
# The nearest singularity on the negative axis, x = -c, from the moment.
c = -median(max(p.real for p in moment.dlog_pade(m, 8 - m).poles
                if abs(p.imag) < 1e-8 and p.real < 0) for m in (3, 4, 5))
delta = glc.Series([0, 2, -1] + [0]*7)       # x = 2δ - δ²
one = glc.Series([1] + [0]*9)
euler = c*delta/((1 + c)*one - delta)        # Eq. (10) solved for x, with x' = 2δ - δ²
for name, series in [("stripe_energy", energy), ("stripe_M", moment)]:
    values["stripe", name] = median(
        fit["value"] for x in (delta, euler)
        for fit in series.compose(x).ida_table(at=1, max_degree=4)["approximants"]
        if fit["status"] == "accepted")

for row in reference:
    calculated = values[row["model"], row["observable"]]
    residual = calculated - float(Fraction(row["source"]))
    row.update(actual=calculated, residual=residual, status="ungraded")
    if row["tolerance"]:
        row["status"] = "match" if abs(residual) <= float(row["tolerance"]) else "mismatch"

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
graded = [row for row in reference if row["tolerance"]]
print(sum(row["status"] == "match" for row in graded), "of", len(graded), "agree")
