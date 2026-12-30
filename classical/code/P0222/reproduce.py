"""Lambeth and Stanley, AIP Conf. Proc. 10, 831 (1973), Eq. (4b) and the polynomials below it.

Classical Heisenberg ferromagnet on the fcc lattice with weaker or stronger bonds between
the xy planes, Eq. (1),
    H = -J_xy [ Σ_<ij>,in plane S_i·S_j + R Σ_<ij>,between planes S_i·S_j ],  R = J_z/J_xy.
High-temperature series for the second moment μ₂ = Σ_r r² <S_0·S_r>, with r in units of the
nearest-neighbour distance. Each site has four neighbours in its plane and eight outside it.
"""
import json
from math import cos, pi, sin
import glc
import glc.experimental as ex

data = {}

# The full lattice through order 6. The coefficient of βⁿ is a polynomial in R of degree n.
cell = glc.unit_cell([0, 1, 1], [1, 0, 1], [1, 1, 0])
site = cell.add_site([0, 0, 0])
data["fcc"] = {}
for R in [-1, -0.75, -0.5, 0, 0.25, 0.5, 0.75, 1]:
    model = glc.model(cell, spin=glc.classical_heisenberg())
    for i, j, k in [[1, 0, 0], [0, 1, 0], [0, 0, 1], [1, -1, 0], [1, 0, -1], [0, 1, -1]]:
        # The z coordinate changes by i + j.
        model.add_exchange(site, site, [i, j, k], -R if i + j else -1)
    # There are over 100,000 clusters. max_clusters adds a count limit to the workspace budget.
    calc = glc.high_temperature(model, order=6, symmetry=True, limits={"max_clusters": 1_000_000})
    calc.add_static_structure_factor({"Sz": glc.spin("z")})
    pairs = calc.run(threads=8).connected_correlations("Sz", "Sz")
    # r = (j+k, i+k, i+j)/√2, and S_0·S_r has three equal components.
    data["fcc"][R] = [sum(3 * ((j+k)**2 + (i+k)**2 + (i+j)**2)/2 * c[n].real
                          for (i, j, k), c in pairs.items()) for n in range(7)]

# For R = 0 the planes are separate square lattices. Order 8.
cell = glc.unit_cell([1, 0], [0, 1])
cell.add_site([0, 0])
model = glc.model(cell, spin=glc.classical_heisenberg())
model.add_exchange(glc.neighbours(cell), -1)
# There are over 100,000 clusters. max_clusters adds a count limit to the workspace budget.
calc = glc.high_temperature(model, order=8, symmetry=True, limits={"max_clusters": 700_000})
calc.add_static_structure_factor({"Sz": glc.spin("z")})
pairs = calc.run(threads=8).connected_correlations("Sz", "Sz")
data["in plane"] = [sum(3 * (i*i + j*j) * c[n].real for (i, j, _), c in pairs.items())
                    for n in range(9)]

# With only the bonds between planes, the lattice is body-centred cubic after turning the
# planes by 45° and stretching the axes. The neighbours are then at (±1, ±1, ±1).
cell = glc.unit_cell([-1, 1, 1], [1, -1, 1], [1, 1, -1])
site = cell.add_site([0, 0, 0])
# Turn the spin at (X, Y, Z) by the angle φX about the z axis. The uniform susceptibility
# of the turned spins is Tχ(φ) = Σ_r cos(φX) <Sˣ_0 Sˣ_r>, which holds the moments in X.
# Through β⁹ the correlations reach |X| = 9, so ten angles are enough.
# The order counts two powers of β that belong to the field.
data["between planes"] = []
for m in range(10):
    phi = pi*m/9
    model = glc.model(cell, spin=glc.classical_heisenberg())
    for shift, X in [([1, 0, 0], -1), ([0, 1, 0], 1), ([0, 0, 1], 1), ([1, 1, 1], 1)]:
        c, s = cos(phi*X), sin(phi*X)
        model.add_exchange(site, site, shift, [[-c, s, 0], [-s, -c, 0], [0, 0, -1]])
    calc = ex.renormalized_high_temperature(model, order=11)
    calc.add_observable("Sx", glc.spin("x"))
    chi = calc.run(threads=8).susceptibility("Sx").coefficients
    data["between planes"].append(list(chi[1:]))

with open("result.json", "w") as f:
    json.dump(data, f)
