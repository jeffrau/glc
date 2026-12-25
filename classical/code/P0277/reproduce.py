"""Haake, Lewenstein and Wilkens, Z. Phys. B 54, 333 (1984), Eqs. (5.1)-(5.4).

Real-space renormalization of the Ising model on the triangular lattice. Three spins σ₁, σ₂, σ₃
on a triangle form a cell with cell spin μ = ±1. From Eqs. (3.1)-(3.5),
    exp(-H'(μ)) = Σ_σ Π_cells ½(1 + μφ) exp(-H(σ)),  φ = p(σ₁ + σ₂ + σ₃ + f σ₁σ₂σ₃),
    H = -(K₁ Σ_(first) + K₂ Σ_(second) + K₃ Σ_(third neighbours)) σ_i σ_j - h₀ Σ_i σ_i,
where each pair counts once and H includes the factor β.

GLC gives -H'(μ), the logarithm of the sum over σ, in powers of each K, together with its
derivative in h₀. The cell spins are fixed in a few patterns. compare.py reads the couplings
between cell spins off these.
"""
import json
from fractions import Fraction
from itertools import product
from math import gcd
import numpy as np
import glc

# Lattice sites are (a, b) in a basis with an angle of 60°, so a² + ab + b² is a squared distance.
# The cell (x, y) has its spins at (x - y, x + 2y) plus one of these corners.
corners = [(0, 0), (1, 0), (0, 1)]

# Bonds between cells, from spin i of one cell to spin j of the cell (u, v) steps away.
bonds = {"K1": [], "K2": [], "K3": []}
for u, v, i, j in product(range(-2, 3), range(-2, 3), range(3), range(3)):
    a = u - v + corners[j][0] - corners[i][0]
    b = u + 2*v + corners[j][1] - corners[i][1]
    if (u, v) > (0, 0):
        for coupling, squared_distance in [("K1", 1), ("K2", 3), ("K3", 4)]:
            if a*a + a*b + b*b == squared_distance:
                bonds[coupling].append((u, v, i, j))

# Random patterns of cell spins that repeat after five cells along x and y.
L = 5
patterns = np.random.default_rng(1).choice([-1, 1], size=(8, L, L)).tolist()
lattice = glc.unit_cell([L, 0], [0, L])
cells = {(x, y): lattice.add_site([x, y]) for x, y in product(range(L), repeat=2)}

data = {"patterns": patterns}
for name, p, f in [("half", Fraction(1, 2), -1), ("quarter", Fraction(1, 4), 1),
                   ("opposite", Fraction(1, 4), -3), ("third", Fraction(1, 3), 0)]:
    # Reversing the three spins of the cells with μ = -1 gives every cell the weight 1 + φ
    # and each of its spins a factor μ. States are listed as often as their weight requires.
    states = list(product([1, -1], repeat=3))
    weights = [int(12*(1 + p*(a + b + c + f*a*b*c))) for a, b, c in states]
    s1, s2, s3 = [np.diag(s) for s in np.repeat(states, np.array(weights)//gcd(*weights), axis=0).T]
    operators = {"σ1": s1, "σ2": s2, "σ3": s3, "sum": s1 + s2 + s3}

    data[name] = {}
    for coupling in bonds:
        exchange = -(s1@s2 + s2@s3 + s3@s1) if coupling == "K1" else 0*s1
        space = glc.local_space(exchange, operators, physical_spins=1)
        # log Z through K₁², K₂ and K₃. The derivative in h₀ has one order less than log Z.
        order = 3 if coupling == "K1" else 2
        data[name][coupling] = []
        for mu in patterns:
            model = glc.model(lattice, sites={site: space for site in cells.values()})
            for (x, y), site in cells.items():
                for u, v, i, j in bonds[coupling]:
                    (X, x2), (Y, y2) = divmod(x + u, L), divmod(y + v, L)
                    model.add_product(site, f"σ{i+1}", cells[x2, y2], f"σ{j+1}", [X, Y],
                                      -mu[x][y]*mu[x2][y2])
            calc = glc.high_temperature(model, order=order)
            calc.add_expectation("M", glc.components(
                [glc.operator(site, "sum", mu[x][y]) for (x, y), site in cells.items()]))
            result = calc.run(threads=8)
            data[name][coupling].append({"log Z": result.log_partition().coefficients[1:order],
                                         "M": result.expectation("M").coefficients})

    # Averages in a cell with μ = 1 at K = 0.
    model = glc.model()
    products = {"σ1": s1, "σ1σ2": s1@s2, "σ1σ2σ3": s1@s2@s3}
    site = model.add_local(0*s1, products, physical_spins=1)
    calc = glc.high_temperature(model, order=2)
    for operator in products:
        calc.add_expectation(operator, glc.operator(site, operator))
    result = calc.run()
    data[name]["averages"] = [result.expectation(operator).coefficients[0] for operator in products]

with open("result.json", "w") as f:
    json.dump(data, f)
