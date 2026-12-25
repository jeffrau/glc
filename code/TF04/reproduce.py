"""Hamer and Guttmann, J. Phys. A 22, 3653 (1989), Tables 1 to 3.

Ising model in a transverse field, Eq. (2.1),
    H = Σ_i [1 - σ₃(i)] - x Σ_<ij> σ₁(i) σ₁(j) - h Σ_i σ₁(i),
and the O(2) and O(3) rotors, Eqs. (2.4) and (2.7),
    H = Σ_i J²(i) - x Σ_<ij> n(i)·n(j) - h Σ_i n₁(i),
where n is a unit vector with two or three components and J its angular momentum. Expanded
in x at h = 0 about σ₃ = 1 or J = 0 on every site. Ground-state energy, gap and
susceptibility to h.
"""
import json
from math import sqrt
import numpy as np
import glc

vectors = {"line": [[1]], "square": [[1, 0], [0, 1]], "tri": [[1, 0], [1/2, sqrt(3)/2]]}
data = {}

# Table 1, Ising model.
for lattice, order in [("square", 9), ("tri", 8)]:
    cell = glc.unit_cell(*vectors[lattice])
    cell.add_site([0, 0])
    # With S = σ/2 the transverse field is 2 and the exchange is -4x. GLC expands in the
    # exchange, so x is set to one. The constant 1 per site is added in compare.py.
    model = glc.model(cell, spin=0.5, field=[0, 0, 2])
    model.add_exchange(glc.neighbours(cell), [[-4, 0, 0], [0, 0, 0], [0, 0, 0]])
    options = dict(axes=[[0, 0, 1]], order=order, algorithm="sites", symmetry=True)

    calc = glc.ising(model, arithmetic="rational", **options)
    calc.add_excitations()
    result = calc.run(threads=8)
    energy = result.energy.coefficients_text
    gap = result.band_series([0, 0]).coefficients_text  # the gap is at zero momentum

    # The response to h is available in floating point only.
    calc = glc.ising(model, **options)
    calc.add_static_response(glc.spin([2, 0, 0]))  # σ₁
    chi = calc.run(threads=8).static_response().susceptibility.coefficients
    data[lattice] = {"E": energy, "gap": gap, "chi": chi}

def rotor(d, j_max):
    """J² and the components of n for angular momentum up to j_max.

    Both follow from up = n₁ + i n₂, as n₁ = (up + up†)/2 and n₂ = (up - up†)/2i.
    """
    if d == 2:
        # States exp(ijθ). Multiplying by exp(iθ) raises j by one.
        j = np.arange(-j_max, j_max + 1)
        up = np.diag(np.ones(2*j_max), -1)
        return np.diag(j**2), {"x": (up + up.T)/2, "y": (up - up.T)/2j}

    # Spherical harmonics Y_jm. Multiplying by n₃ = cos θ or up = sin θ exp(iφ) gives
    # harmonics with j ± 1.
    index = {(j, m): i for i, (j, m) in enumerate(
        (j, m) for j in range(j_max + 1) for m in range(-j, j + 1))}
    z = np.zeros((len(index), len(index)))
    up = np.zeros_like(z)
    for (j, m), i in index.items():
        if j < j_max:
            norm = (2*j + 1)*(2*j + 3)
            z[index[j+1, m], i] = z[i, index[j+1, m]] = sqrt(((j + 1)**2 - m**2)/norm)
            up[index[j+1, m+1], i] = -sqrt((j + m + 1)*(j + m + 2)/norm)
            up[i, index[j+1, m-1]] = sqrt((j - m + 1)*(j - m + 2)/norm)
    return (np.diag([j*(j + 1) for j, m in index]),
            {"x": (up + up.T)/2, "y": (up - up.T)/2j, "z": z})

# Tables 2 and 3, rotors. Highest order of each quantity. The paper goes to order 8 for
# O(2), and for O(3) to order 6 on the line and square lattices and 5 on the triangular
# one, with one more order for the gap in two dimensions.
orders = {
    (2, "line"): dict(gap=8, chi=8),
    (2, "square"): dict(gap=7, chi=7, E=8),
    (2, "tri"): dict(gap=6, chi=6, E=8),
    (3, "line"): dict(gap=6, chi=6),
    (3, "square"): dict(gap=6, chi=6),
    (3, "tri"): dict(gap=5, chi=5),
}
for (d, lattice), highest in orders.items():
    series = {}
    for quantity, order in highest.items():
        # Each factor of n changes j by one. At order x^n a site can therefore reach at most
        # j = n/2 and return to j = 0. The excitation or the two factors of the field h
        # allow one more.
        j_max = order//2 + (quantity != "E")
        J2, n = rotor(d, j_max)
        model = glc.model(glc.unit_cell(*vectors[lattice]))
        site = model.add_local(J2, n)
        for component in n:
            model.add_product(glc.neighbours(model.cell), component, component, -1)
        calc = glc.local_product(model, order=order, algorithm="abstract_graphs")
        if quantity == "gap":
            calc.add_excitations()
        if quantity == "chi":
            calc.add_static_response(glc.operator(site, "x"))
        result = calc.run(threads=8)

        if quantity == "gap":
            # The d states with j = 1 stay degenerate at zero momentum.
            branch, = result.branches([0]*len(vectors[lattice]))
            series["gap"] = branch["energy"]
        if quantity == "chi":
            series["chi"] = result.static_response(per="cell").susceptibility.coefficients
        series["E"] = result.energy_per_cell.coefficients  # the last run has the highest order
    data[f"{d}_{lattice}"] = series

with open("result.json", "w") as f:
    json.dump(data, f)
