import json, glc
outputs = {}
"""Magnetization plateaux in N-leg spin ladders"""


# Sample the leg anisotropy to recover the polynomial gap coefficients of Eq. (4.1).
data = {}
cell = glc.unit_cell([1])
a, b = [cell.add_site(x) for x in [[0], [0.5]]]
for name, j in [('xxz_-0.5', -0.5), ('xxz_-1.5', -1.5), ('xxz_-1', -1), ('xxz_0.5', 0.5), ('xxz_0.7', 0.7),
 ('xxz_0', 0), ('xxz_1.5', 1.5), ('xxz_1', 1)]:
    model = glc.model(cell, spin=0.5)
    model.add_exchange(a, b, [0], 1)
    model.add_exchange(a, a, [1], [[1, 0, 0], [0, 1, 0], [0, 0, j]])
    model.add_exchange(b, b, [1], [[1, 0, 0], [0, 1, 0], [0, 0, j]])
    # The long ladder series requires the engine's vacuum bridge certificate.
    limits = dict(require_vacuum_bridge=False)
    calc = glc.local_product(model, order=6, blocks=[[a, b]], limits=limits)
    calc.add_excitations(momenta=[])
    data[name] = calc.run(threads=3).to_dict()

outputs["base"] = data

"""Cabra, Honecker and Pujol, Eqs. (4.3)–(4.10). Set the rung exchange to one."""


# Pick fields inside each plateau, near the edge where the desired spin flip is lowest.
data = {}
for shape, fields, order in [("open3", [0.25, 1.25], 4), ("tube4", [0.4, 1.2, 1.8], 4),
                             ("open4", [0.4, 0.9, 1.5], 2)]:
    for h in fields:
        for delta in [-1, 0, 1, -2, 2, 0.5]:  # Recover the XXZ polynomial and check at 1/2.
            leg = [[1, 0, 0], [0, 1, 0], [0, 0, delta]]
            if shape == "tube4":
                plane = glc.model(glc.unit_cell([1, 0], [0, 1]), field=[0, 0, h])
                s = plane.add_spin(0.5)
                plane.add_exchange(s, s, [0, 1], 1)
                plane.add_exchange(s, s, [1, 0], leg)
                model = glc.cylinder(plane, axis=[1, 0], wrap=[0, 4]).model
                calc = glc.local_product(model, blocks=[model.cell.sites], order=order)
            else:
                # Only the leg exchange carries J/J'. Treat one open rung as a block.
                rung = glc.block()
                spins = [rung.add_spin(0.5) for _ in range(3 if shape == "open3" else 4)]
                for a, b in zip(spins, spins[1:]):
                    rung.add_exchange(a, b, 1)
                model = glc.model(field=[0, 0, h])
                site = model.add_site(rung)
                for spin in spins:
                    model.add_exchange(site[spin], site[spin], [1], leg)
                calc = glc.local_product(model, order=order)
            calc.add_excitations(momenta=[])
            data[f"{shape}_{h}_{delta}"] = calc.run(threads=3).to_dict()

outputs["rungs"] = data

with open("result.json", "w") as f:
    json.dump(outputs, f, default=str, allow_nan=False)
