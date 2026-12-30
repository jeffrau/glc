"""Jasnow and Wortis, Phys. Rev. 176, 739 (1968), Appendix A.

Classical spins with anisotropic exchange on the fcc lattice, Eq. (2.1) without a field,
    -βH = v Σ_<12> Σ_α η_α S_α(1) S_α(2),  |S| = 1,  v = βJ.
The spins can point anywhere on the sphere, also when one or two of the η_α vanish.
High-temperature series in v for Eqs. (2.8a) and (2.8b),
    χ_α = Σ_r <S_α(0) S_α(r)>,  μ_2^α = Σ_r r² <S_α(0) S_α(r)>,
with the nearest-neighbour distance as the unit of length.
"""
import json
from fractions import Fraction
import glc
import glc.experimental as ex

cell = glc.unit_cell([0, 1, 1], [1, 0, 1], [1, 1, 0])
cell.add_site([0, 0, 0])

# η_x = η_y, η_z and the component α that the appendix lists.
cases = {"axial": (0, 1, "z"), "prolate": (Fraction(1, 2), 1, "z"),
         "isotropic": (1, 1, "z"), "plane": (1, 0, "x")}
data = {}
for name, (eta_xy, eta_z, axis) in cases.items():
    model = glc.model(cell, spin=glc.classical_heisenberg())
    model.add_exchange(glc.neighbours(cell), [[-eta_xy, 0, 0], [0, -eta_xy, 0], [0, 0, -eta_z]])

    # The order counts two powers of β that belong to the field, so 10 gives χ through v⁸.
    calc = ex.renormalized_high_temperature(model, order=10, arithmetic="rational")
    calc.add_observable("S", glc.spin(axis))
    chi = calc.run(threads=8).susceptibility("S").coefficients[1:]

    # Correlations for every r, through v⁷. The paper goes to v⁸. There are over 100,000 clusters.
    # max_clusters adds a count limit to the workspace budget.
    calc = glc.high_temperature(model, order=7, symmetry=True, limits={"max_clusters": 3_000_000})
    calc.add_static_structure_factor({"S": glc.spin(axis)})
    pairs = calc.run(threads=8).connected_correlations("S", "S")
    mu = [0]*8
    for (i, j, k), series in pairs.items():
        r2 = ((j+k)**2 + (i+k)**2 + (i+j)**2)/2  # Neighbours are √2 apart in cubic coordinates.
        for n, c in enumerate(series):
            mu[n] += r2 * c.real

    data[name] = {"chi": [str(c) for c in chi], "mu": mu}

with open("result.json", "w") as f:
    json.dump(data, f)
