"""White, Sundar and Hazzard, arXiv:1710.07696 (2017), Figs. 2-4.

Dynamics after a quench from a product state, on the square and cubic lattices. With Pauli
matrices, Eqs. (4) and (5),
    H_Ising = -J Σ_<ij> σᶻ_i σᶻ_j - h Σ_i σˣ_i,
    H_XXZ = -J⊥ Σ_<ij> (σˣ_i σˣ_j + σʸ_i σʸ_j) - Jz Σ_<ij> σᶻ_i σᶻ_j.
Numerical linked cluster expansion in connected sets of sites, Eqs. (1)-(3), for <σˣ> and for
the connected correlation of nearest neighbours. Order n has clusters of up to n sites. The
paper goes to n = 10. The time is in units of 1/J, or of 1/J⊥ for the XXZ model.
"""
import csv
import json
from math import sin, cos, pi
import glc

square, cubic = [[1, 0], [0, 1]], [[1, 0, 0], [0, 1, 0], [0, 0, 1]]
ising, xxz = (0, 0, 1), (1, 1, 0.15)  # the couplings of σˣσˣ, σʸσʸ and σᶻσᶻ
x, z = [1, 0, 0], [0, 0, 1]
theta = 0.1*pi/2  # from the z axis in the x-z plane
tilted = [sin(theta), 0, cos(theta)]

# Lattice, couplings, h, direction of the spins at t = 0 and largest n.
runs = {
    "squareI": (square, ising, 1, x, 8),         # Fig. 2(a)
    "squareX": (square, xxz, 0, x, 8),           # Fig. 2(b)
    "cubic": (cubic, ising, 0, x, 7),            # Fig. 3, exact with a site and its 6 neighbours
    "squareIz": (square, ising, 1, z, 8),        # Fig. 4(a)
    # The caption of Fig. 4 says J⊥ = 0.15 Jz. The figure says Jz = 0.15 J⊥, which is used here.
    "squareXtilt": (square, xxz, 0, tilted, 8)}  # Fig. 4(b)

# Evaluate at the times read from the figures.
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))
times = {}
for row in reference:
    times.setdefault(row["model"], set()).add(float(row["time"]))
times = {name: sorted(values) for name, values in times.items()}

def exchange(J):
    """-J σσ in terms of S = σ/2."""
    return [[-4*J[0], 0, 0], [0, -4*J[1], 0], [0, 0, -4*J[2]]]

data = {}
for name, (axes, J, h, direction, order) in runs.items():
    cell = glc.unit_cell(*axes)
    a = cell.add_site([0]*len(axes))
    model = glc.model(cell, spin=0.5, field=[2*h, 0, 0])
    for step in axes:
        model.add_exchange(a, a, step, exchange(J))
    calc = glc.quench_nlce(model, initial=glc.spin_product(direction), times=times[name],
                           expansion=glc.sites(), order=order)
    calc.add_expectation("sigma_x", glc.spin([2, 0, 0]))
    result = calc.run(threads=8)
    # Summed through clusters of 1, 2, 3, ... sites.
    data[name] = {"t": times[name], "sigma_x": result.expectation("sigma_x").values}

# Fig. 2(c), <σˣ_i σˣ_j> - <σˣ_i><σˣ_j> with j one step along x from i, in the model of Fig. 2(a).
# The product is taken on each cluster before the smaller clusters are subtracted. The paper does
# not say so. It is inferred from the figure, where the product of the summed means misses 30 of
# the 116 points. For this, put two copies a and b of the magnet on the lattice, with no coupling
# between them. Then <σˣ_i σˣ_j> with both spins in copy a is the correlation. With i in a and j
# in b it is the product of the two means. The expansion is in cells, each with one site of both
# copies.
model = glc.model(glc.unit_cell(*square), field=[2, 0, 0])
a = model.add_spin(0.5, [0, 0])
b = model.add_spin(0.5, [0.1, 0])  # The position only has to differ from that of a.
for spin in (a, b):
    for step in square:
        model.add_exchange(spin, spin, step, exchange(ising))
model.add_exchange(a, b, [1, 0], 0)  # GLC measures on declared bonds only.
calc = glc.quench_nlce(model, initial=glc.spin_product(x), times=times["squarePair"],
                       expansion=glc.cells(), order=6, solver="krylov")
for name, j in [("correlation", a), ("product", b)]:
    bond = model.cell.bond(a, j, [1, 0])
    calc.add_expectation(name, glc.bond_operator(bond, [[4, 0, 0], [0, 0, 0], [0, 0, 0]]))
result = calc.run(threads=8)
data["squarePair"] = {"t": times["squarePair"]}
for name in ("correlation", "product"):
    data["squarePair"][name] = result.expectation(name, per="cell").values

with open("result.json", "w") as f:
    json.dump(data, f)
