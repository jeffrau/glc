import json, glc
outputs = {}

# The strong bond is the rung. The two leg links perturb the rung singlet.
data = {}
cell = glc.unit_cell([1])
a, b = [cell.add_site(x) for x in [[0], [0.5]]]
model = glc.model(cell, spin=0.5)
model.add_exchange(a, b, [0], 1)
model.add_exchange(a, a, [1], 1)
model.add_exchange(b, b, [1], 1)
# Sparse waves limit storage for the excited-state amplitudes.
limits = dict(max_local_workspace_bytes=12 * 1024**3)
calc = glc.local_product(model, order=13, blocks=[[a, b]], wave_storage="sparse", limits=limits)
calc.add_excitations(momenta=[])
data['rung_y0_5'] = calc.run(threads=3).to_dict()

outputs["base"] = data

rung = glc.block()
legs = [rung.add_spin(0.5) for _ in range(4)]
for a, b in zip(legs, legs[1:]):
    rung.add_exchange(a, b, 1)

model = glc.model()
site = model.add_site(rung)
for leg in legs:
    model.add_exchange(site[leg], site[leg], [1], 1)

# Select the low triplets separately, then keep all three to test mixing. Level 7 is a singlet.
data = {}
for parity, levels in [("odd", [1, 2, 3]), ("even", [4, 5, 6]),
                       ("joint", [1, 2, 3, 4, 5, 6, 8, 9, 10])]:
    calc = glc.local_product(model, order=2)
    calc.add_excitations(levels=[levels], momenta=[])
    result = calc.run(threads=3)
    data[parity] = result.to_dict()

# The joint bands at k = 0, pi/2 and pi resolve all harmonics through second order.
data["bands"] = result.band_branches([[0], [0.25], [0.5]])

outputs["dispersion"] = data

# Order both dimers from outside in so reflection exchanges them directly.
dimer = glc.block()
outer, inner = dimer.add_spin(0.5), dimer.add_spin(0.5)
dimer.add_exchange(outer, inner, 1)

data = {}
for ratio in [-1, 0, 1, 0.5]:  # J' perpendicular / J, with 1/2 as a check
    model = glc.model()
    left, right = model.add_site(dimer), model.add_site(dimer)
    model.add_exchange(left[inner], right[inner], [0], ratio)
    for spin in (left[outer], left[inner], right[inner], right[outer]):
        model.add_exchange(spin, spin, [1], 1)

    calc = glc.local_product(model, order=2)
    calc.add_excitations(momenta=[])
    data[str(ratio)] = calc.run(threads=3).to_dict()

outputs["dimers"] = data

with open("result.json", "w") as f:
    json.dump(outputs, f, default=str, allow_nan=False)
