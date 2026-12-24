import json, glc
outputs = {}
"""Magnetization Curves of Antiferromagnetic Heisenberg Spin-1/2 Ladders"""


# Identical leg couplings perturb the rung singlets. Retain the one-triplet hopping series.
data = {}
cell = glc.unit_cell([1])
a, b = [cell.add_site(x) for x in [[0], [0.5]]]
model = glc.model(cell, spin=0.5)
model.add_exchange(a, b, [0], 1)
model.add_exchange(a, a, [1], 1)
model.add_exchange(b, b, [1], 1)
# Sparse waves limit storage for the excited-state amplitudes.
# Keep the original memory allowance for the local wave functions.
limits = dict(max_local_workspace_bytes=12 * 1024**3)
calc = glc.local_product(model, order=13, blocks=[[a, b]], wave_storage="sparse", limits=limits)
calc.add_excitations(momenta=[])
data['rung_y0_5'] = calc.run(threads=3).to_dict()

outputs["base"] = data

"""Three-leg plateau and saturation of Heisenberg ladders, Eqs. (5)–(7)."""


rung = glc.block()
a, b, c = [rung.add_spin(0.5) for _ in range(3)]
rung.add_exchange(a, b, 1)
rung.add_exchange(b, c, 1)

data = {}
# At J=0 the open three-leg ladder has a 1/3 plateau between h=0 and h=1.5.
for h in [0.2, 1.3, 2.5]:
    model = glc.model(field=[0, 0, h])
    site = model.add_site(rung)
    for leg in (a, b, c):
        model.add_exchange(site[leg], site[leg], [1], 1)
    calc = glc.local_product(model, order=3)
    calc.add_excitations(momenta=[])
    data[f"open_{h}"] = calc.run(threads=3).to_dict()

# Start above saturation. Odd circumferences have two equivalent minima around the tube.
plane = glc.model(glc.unit_cell([1, 0], [0, 1]), field=[0, 0, 2.5])
plane.add_spin(0.5)
plane.add_exchange([bond.reversed() for bond in glc.neighbours(plane.cell)], 1)
for width in [3, 4, 5, 6]:
    model = glc.cylinder(plane, axis=[1, 0], wrap=[0, width]).model
    calc = glc.local_product(model, blocks=[model.cell.sites], order=3)
    calc.add_excitations(momenta=[])
    data[f"tube_{width}"] = calc.run(threads=3).to_dict()

outputs["plateau"] = data

with open("result.json", "w") as f:
    json.dump(outputs, f, default=str, allow_nan=False)
