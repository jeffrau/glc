"""Psaroudaki et al., Phys. Rev. B 85, 014412 (2012), arXiv:1111.5017. NiCl2-4SC(NH2)2.

Spin 1 on the simple cubic lattice with a large easy-plane anisotropy D, Eq. (1),
    H = Σ_iν J_ν S_i·S_{i+ν} + Σ_i [D (Sᶻ_i)² + gμ_B H Sᶻ_i],  ν = x, y, z.
Above the saturation field every spin has Sᶻ = -1. Two excitations are followed to third
order in J/D: the magnon ε(k), where one spin has Sᶻ = 0, and the single-ion bound state
E(k), where one spin has Sᶻ = +1. Energies are in units of D.
"""
import json
import glc

h = 3.5  # gμ_B H/D. It adds h to ε and 2h to E, and nothing else.
Sx, Sy, Sz = glc.spin_components()

def excitations(cell, couplings, momenta):
    """Series [ε(k), E(k)] at each momentum. The coupling to the neighbour at r is couplings[r]."""
    site = cell.add_site([0]*len(momenta[0]))
    model = glc.model(cell, spin=1, field=[0, 0, -h])  # GLC writes the field as -h·S
    model.set_onsite(site, Sz**2)
    for r, J in couplings.items():
        model.add_exchange(site, site, r, J)
    calc = glc.high_field(model, order=3)
    calc.add_excitations(levels="all")
    # The two branches at each momentum, lowest first.
    return [[branch["energy"] for branch in point["branches"]]
            for point in calc.run().band_branches(momenta)]

x, y, z = (1, 0, 0), (0, 1, 0), (0, 0, 1)
data = {"cubic": [], "chain": []}

# At order n the energy is a homogeneous polynomial of degree n in Jx, Jy, Jz.
# These ten points fix all of its coefficients for n ≤ 3.
for Jx in range(4):
    for Jy in range(4 - Jx):
        J = [Jx, Jy, 3 - Jx - Jy]
        magnon, bound = excitations(glc.unit_cell(x, y, z), dict(zip([x, y, z], J)), [[0, 0, 0]])[0]
        data["cubic"].append({"J": J, "magnon": magnon, "bound": bound})

# A single chain, J_z = J alone. Seven momenta fix the coefficients of cos(lk) for l ≤ 3.
momenta = [[i/7] for i in range(7)]  # k/2π
for k, (magnon, bound) in zip(momenta, excitations(glc.unit_cell([1]), {(1,): 1}, momenta)):
    data["chain"].append({"k/2π": k[0], "magnon": magnon, "bound": bound})

with open("result.json", "w") as f:
    json.dump(data, f)
