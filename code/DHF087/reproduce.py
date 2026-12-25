"""Coester, Malitz, Fey and Schmidt, Phys. Rev. B 88, 184402 (2013). Diamond Ising chain, Eq. (2),

    H = -J Σ_ν (σᶻ_ν,2 σᶻ_ν,1 + σᶻ_ν,2 σᶻ_ν,3 + σᶻ_ν,3 σᶻ_ν+1,2 ± σᶻ_ν,1 σᶻ_ν+1,2) - h Σ_i σˣ_i,
with three spins in cell ν. The upper sign is the unfrustrated chain. With the lower sign every
plaquette is frustrated. Energies of a single spin flip in units of 2h, expanded in
x = J/2h about the state aligned with the field, to order 12 without and 14 with frustration.
"""
import json
import glc

# H/2h with σ = 2S has a field of 1 and exchange -4x.
def ising(J):
    return [[0, 0, 0], [0, 0, 0], [0, 0, J]]

results = {}
for name, sign, order in [("tfim_diamond", 1, 12), ("tfim_flux", -1, 14)]:
    cell = glc.unit_cell([1])
    s1, s2, s3 = [cell.add_site([0]) for _ in range(3)]
    model = glc.model(cell, spin=0.5, field=[1, 0, 0])
    model.add_exchange(s2, s1, [0], ising(-4))
    model.add_exchange(s2, s3, [0], ising(-4))
    model.add_exchange(s3, s2, [1], ising(-4))
    model.add_exchange(s1, s2, [1], ising(-4*sign))
    calc = glc.high_field(model, order=order)
    calc.add_excitations()
    results[name] = calc.run(threads=8)

# Two more series that explain the mismatches (see compare.py). The first is the energy without
# a flip of an open frustrated chain of eight plaquettes, with spins 2, 1, 3, 2, 1, 3, ..., 2.
cell = glc.unit_cell([1])
spins = [cell.add_site([0]) for _ in range(25)]
model = glc.model(cell, spin=0.5, field=[1, 0, 0])
for i in range(0, 24, 3):
    s2, s1, s3, next_s2 = spins[i:i+4]
    model.add_exchange(s2, s1, [0], ising(-4))
    model.add_exchange(s2, s3, [0], ising(-4))
    model.add_exchange(s3, next_s2, [0], ising(-4))
    model.add_exchange(s1, next_s2, [0], ising(4))
chain = glc.high_field(model, order=14).run(threads=8)

# The second is the unfrustrated chain when a flip moves by at most four cells.
short = results["tfim_diamond"].to_dict()
short["hopping"] = [hop for hop in short["hopping"] if abs(hop["delta"][0]) <= 4]
results["four cells"] = glc.Result(short)

# Energies of the three bands at zero momentum, lowest first. The frustrated bands are flat.
data = {name: [band["energy"] for band in result.band_branches([[0]])[0]["branches"]]
        for name, result in results.items()}
data["eight plaquettes"] = chain.energy_per_cell.coefficients

with open("result.json", "w") as f:
    json.dump(data, f)
