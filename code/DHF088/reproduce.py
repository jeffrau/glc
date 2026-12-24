"""Frustrated square bilayer, Fig. 2. J1 = 0.1, J2 = κ J1 in rung units."""
import json
import glc

# Each square-lattice site is a rung with one spin in each layer.
rung = glc.block()
top, bottom = rung.add_spin(0.5), rung.add_spin(0.5)
rung.add_exchange(top, bottom, 1)

data = {}
for kappa in (0.1, 0.5, 0.9):
    model = glc.model(glc.unit_cell([1, 0], [0, 1]))
    site = model.add_site(rung)
    edges = glc.neighbours(model.cell)
    diagonals = glc.neighbours(model.cell, shell=2)
    for spin in (site[top], site[bottom]):
        for bonds, exchange in ((edges, 1), (diagonals, kappa)):
            for bond in bonds:
                # Orient the links along positive x (or positive y on vertical edges).
                model.add_exchange(spin, spin, bond.reversed().shift, exchange)

    # The diagonals double the coordination and increase the cluster count.
    calc = glc.local_product(model, order=7, symmetry=True, limits=dict(max_clusters=6_000_000))
    calc.add_excitations(momenta=[[0, 0], [0.5, 0], [0.5, 0.5]])
    data[kappa] = calc.run(threads=10).to_dict()

with open("result.json", "w") as f:
    json.dump(data, f, allow_nan=False)
