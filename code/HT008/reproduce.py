import json, glc
outputs = {}
"""Eighth-order high-temperature expansion for general Heisenberg Hamiltonians"""


# Use ordinary powers of inverse temperature for the energy derivatives and uniform response.
data = {}
cell = glc.unit_cell([1])
a = cell.add_site([0])
model = glc.model(cell, spin=0.5)
model.add_exchange(glc.neighbours(cell), 1)
calc = glc.high_temperature(model, order=15)
calc.add_observable("spin", glc.spin("z"))
data['heisenberg_chain'] = calc.run(threads=3).to_dict()

cell = glc.unit_cell([1, 0], [0, 1])
a = cell.add_site([0, 0])
model = glc.model(cell, spin=0.5)
model.add_exchange(glc.neighbours(cell), 1)
calc = glc.high_temperature(model, order=7, symmetry=True)
calc.add_observable("spin", glc.spin("z"))
data['heisenberg_square'] = calc.run(threads=3).to_dict()

cell = glc.unit_cell([1, 0], [0, 1])
a = cell.add_site([0, 0])
model = glc.model(cell, spin=0.5)
model.add_exchange(a, a, [1, 0], 1)
model.add_exchange(a, a, [0, 1], 1)
model.add_exchange(a, a, [1, 1], 0.5)
model.add_exchange(a, a, [1, -1], 0.5)
limits = dict(max_clusters=1_500_000)
calc = glc.high_temperature(model, order=7, symmetry=True, limits=limits)
calc.add_observable("spin", glc.spin("z"))
data['j1j2_square'] = calc.run(threads=3).to_dict()

outputs["base"] = data

"""Pyrochlore antiferromagnet, Appendix C for three spins."""

cell = glc.unit_cell([0, .5, .5], [.5, 0, .5], [.5, .5, 0], coordinates="fractional")
for position in ([0, 0, 0], [.5, 0, 0], [0, .5, 0], [0, 0, .5]):
    cell.add_site(position)
data = {}
for s in [0.5, 1, 1.5]:
    model = glc.model(cell, spin=s)
    model.add_exchange(glc.neighbours(cell), 1)
    # The two field derivatives leave χ through β⁸ at thermal order nine.
    arithmetic = "rational" if s == 0.5 else None
    # The S = 3/2 trace exceeded 1.6 GiB per worker. Allow 6 GiB per worker there.
    limits = dict(max_local_workspace_bytes=30*1024**3) if s == 1.5 else {}
    calc = glc.high_temperature(model, order=9, symmetry=True, arithmetic=arithmetic, limits=limits)
    calc.add_observable("z", glc.spin("z"))
    data[s] = calc.run(threads=5).to_dict()

outputs["pyrochlore"] = data

with open("result.json", "w") as f:
    json.dump(outputs, f, default=str, allow_nan=False)
