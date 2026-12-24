"""Curie-reduced susceptibility on the semi-simple cubic network of Fig. 1."""
from itertools import product
import json
import glc

cell = glc.unit_cell([2,0,0], [0,2,0], [0,0,2])
for p in product(range(2), repeat=3):
    cell.add_site(p)
bonds = []
for bond in glc.neighbours(cell):
    if -1 in bond.vector:
        bond = bond.reversed()
    axis = bond.vector.index(1)
    p = bond.a.position
    if p[axis] == p[(axis+1) % 3]:
        bonds.append(bond)

data = {}
for spin, n in [(0.5,14), (1.0,8), (2.5,7), (5.0,5)]:
    model = glc.model(cell, spin=spin)
    model.add_exchange(bonds, -2)
    # Two field insertions are required beyond the last exchange order.
    algo = "abstract_graphs" if spin <= 1 else None
    calc = glc.high_temperature(model, order=n+2, algorithm=algo, limits=dict(max_clusters=6000000),
                                arithmetic="rational" if spin == 0.5 else None)
    calc.add_observable("z", glc.spin("z"))
    r = calc.run(threads=2 if spin == 0.5 else 1)
    assert not algo or r["algorithm"] == algo
    data[spin] = r.to_dict()["series"]["susceptibility_per_site"]["coefficients"]
with open("result.json", "w") as f:
    json.dump(data, f, allow_nan=False)
