"""Metavitsiadis, Psaroudaki and Brenig, Phys. Rev. B 101, 235143 (2020). Sawtooth chain, Eq. (1),

    H = J1 Σ_j S_j·S_{j+1} + J2 Σ_{j even} S_j·S_{j+2} - Σ_j h_j Sᶻ_j,
with spin 1/2 and h_j = g_j μ_B B. The sites with even j are the valleys. The field is h, except
for h - δh on every second valley. Energies of one flipped spin in the polarized state at
J1 = 2 J2, where the lowest band is flat for δh = 0, in units of J2.
"""
import json
import glc

J1, J2, h = 2, 1, 6  # above the saturation field, h = 4 J2 for δh = 0
cell = glc.unit_cell([4])
sites = [cell.add_site([j]) for j in range(4)]
momenta = [[0], [0.25], [0.5]]  # up to the zone boundary of the four-site cell

data = {"h": h, "momenta": momenta, "energy": []}
for dh in [0, 1e-5, -1e-5]:
    model = glc.model(cell, spin=0.5, field=[0, 0, h])
    model.set_field(sites[0], [0, 0, h - dh])
    model.add_exchange(glc.neighbours(cell), J1)
    model.add_exchange(sites[0], sites[2], [0], J2)
    model.add_exchange(sites[2], sites[0], [1], J2)
    # Exchange conserves the number of flipped spins, so the first order in it is exact here.
    calc = glc.high_field(model, order=1)
    calc.add_excitations()
    bands = [list(point["energies"]) for point in calc.run().spectrum(momenta)]
    data["energy"].append({"dh": dh, "bands": bands})

with open("result.json", "w") as f:
    json.dump(data, f)
