"""Schäfer, Hagymási, Moessner and Luitz, Phys. Rev. B 102, 054408 (2020).

Pyrochlore Heisenberg antiferromagnet, S = 1/2, Eq. (1) in zero field,
    H = Σ_<ij> S_i·S_j.
Heat capacity, entropy and susceptibility from two numerical linked cluster expansions: one in
tetrahedra, where order n has n of them, and one in single sites, where order n has n sites.
"""
import csv
import json
import glc

cell = glc.unit_cell([0, 1, 1], [1, 0, 1], [1, 1, 0], coordinates="fractional")
for position in ([0, 0, 0], [1/2, 0, 0], [0, 1/2, 0], [0, 0, 1/2]):
    cell.add_site(position)
bonds = glc.neighbours(cell)
model = glc.model(cell, spin=0.5)
model.add_exchange(bonds, 1)

# Evaluate at the temperatures read from the figures.
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

data = {}
for name, clusters, order in (("tetra", glc.simplices(4, bonds=bonds), 6),
                              ("sites", glc.sites(), 8)):
    T = sorted({float(row["x"]) for row in reference if row["model"] == name})
    # Double precision is much faster for the 19 spins of six tetrahedra.
    calc = glc.nlce(model, expansion=clusters, order=order, temperatures=T, arithmetic="double")
    calc.add_observable("z", glc.spin("z"))
    result = calc.run(threads=8)
    # Values per spin, summed through each order.
    data[name] = {"T": T}
    for quantity, values in (("heat", result.heat_capacity()), ("entropy", result.entropy()),
                             ("chi", result.susceptibility("z"))):
        data[name][quantity] = {n: values.at_order(n) for n in range(1, order + 1)}

with open("result.json", "w") as f:
    json.dump(data, f)
