"""Fig. 5 at θ = 0. Unit rung exchange and exchange λ in one plane only."""
import json
import glc

cell = glc.unit_cell([1, 0, 0], [0, 1, 0], [0, 0, 3], dimension=2)
a, b = cell.add_site([0, 0, 0]), cell.add_site([0, 0, 1])
model = glc.model(cell, spin=0.5)
model.add_exchange(a, b, [0, 0], 1)
for offset in ([1, 0], [0, 1]):
    model.add_exchange(a, a, offset, 1)

q = [0.5, 0.5]  # (π, π), with opposite fields on the two layers
response = glc.local_product(model, blocks=[[a, b]], order=8, symmetry=True)
response.add_static_response(glc.spin("z", weights=[1, -1]), wavevector=q)
chi = response.run(threads=4).static_response().susceptibility.coefficients

triplet = glc.local_product(model, blocks=[[a, b]], order=8, symmetry=True, wave_storage="sparse")
triplet.add_excitations()
branch, = triplet.run(threads=3).band_branches([q])[0]["branches"]
assert branch["multiplicity"] == 3
with open("result.json", "w") as f:
    json.dump(dict(chi=chi, gap=branch["energy"]), f, indent=2, allow_nan=False)
