"""Kuz'min, Kuzian and Richter, Eur. Phys. J. Plus 135, 750 (2020), Tables 1 and 2.

Heisenberg model on the semi-simple cubic lattice of Fig. 1, Eq. (1),
    H = -2J Σ_<ij> S_i·S_j + g μ_B H Σ_i Sᶻ_i,  J = 1.
The lattice is simple cubic with every second bond along each axis removed, which leaves three
bonds per site. High-temperature series for the zero-field susceptibility per site.
"""
import json
from itertools import product
import glc

# From a site (x, y, z) the bond along +x stays if x - y is even, along +y if y - z is even and
# along +z if z - x is even. The pattern repeats after two sites in each direction.
cell = glc.unit_cell([2, 0, 0], [0, 2, 0], [0, 0, 2])
for position in product(range(2), repeat=3):
    cell.add_site(position)
bonds = []
for bond in glc.neighbours(cell):
    if -1 in bond.vector:
        bond = bond.reversed()  # now along +x, +y or +z
    axis = bond.vector.index(1)
    start = bond.a.position
    if start[axis] == start[(axis + 1) % 3]:
        bonds.append(bond)

# Highest power n of x = J/kT for each spin. The paper goes to 14 for spin 1/2 and to 10 for the
# other three. Abstract graphs give the two longer series.
data = {}
for S, n, algorithm in [(0.5, 14, "abstract_graphs"), (1.0, 8, "abstract_graphs"),
                        (2.5, 7, None), (5.0, 5, None)]:
    model = glc.model(cell, spin=S)
    model.add_exchange(bonds, -2)
    # The order counts two powers of β that belong to the field. Rational arithmetic, for
    # spin 1/2 only, gives the integers exactly.
    calc = glc.high_temperature(model, order=n+2, algorithm=algorithm,
                                arithmetic="rational" if S == 0.5 else None)
    calc.add_observable("Sz", glc.spin("z"))
    chi = calc.run(threads=8).susceptibility("Sz")
    data[S] = [str(c) for c in chi.coefficients]

with open("result.json", "w") as f:
    json.dump(data, f)
