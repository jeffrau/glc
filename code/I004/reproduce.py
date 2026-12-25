"""Albuquerque, Hamer and Oitmaa, Phys. Rev. B 79, 054412 (2009). Spin-1 chain with anisotropy.

    H = J Σ_i S_i·S_{i+1} - D Σ_i (Sᶻ_i)².
Three expansions of Sec. II A, each with the split H₀ + λV. The Néel energy and moment go to order 18
and all excitation energies to order 14.
    Large D       H₀ = |D| Σ (Sᶻ)² with D < 0, and V is the whole exchange. The ground state of H₀
                  has Sᶻ = 0 everywhere. An excitation is one site with Sᶻ = ±1.
    Néel          H₀ has the anisotropy and J Σ Sᶻ_i Sᶻ_{i+1}, and V the transverse exchange. An
                  excitation is one site with Sᶻ = 0 in the Néel state, called holon-spinon.
    Staggered     The Néel expansion at D = 0 with the extra term (1 - λ) Σ (-1)^i Sᶻ_i of
    field         Eq. (9), which vanishes at λ = 1.

For the last two, rotating every second spin by π about y turns the Néel state into a ferromagnet
with one site per cell: Sˣ and Sᶻ change sign on these sites and Sʸ does not.
"""
import json
import glc

_, _, Sz = glc.spin_components()
cell = glc.unit_cell([1])
site = cell.add_site([0])

data = {}

# Large D, in units of |D|. The series are in λ = J/|D|.
model = glc.model(cell, spin=1)
model.set_onsite(site, Sz**2)
model.add_exchange(site, site, [1], 1)
# Sparse storage of the perturbed states limits the memory at this order.
calc = glc.local_product(model, order=14, wave_storage="sparse")
momenta = [[k/40] for k in range(41)]  # q from 0 to 2π, in units of 2π
calc.add_excitations(momenta=momenta)
data["large D"] = []
for point in calc.run(threads=8).band_branches(momenta):
    branch, = point["branches"]  # Sᶻ = 1 and Sᶻ = -1 have the same energy.
    data["large D"].append(branch["energy"])

def neel(D, order, field=0):
    """Néel expansion with J = 1. The staggered field is (1 - λ) times `field`."""
    model = glc.model(cell, spin=1)
    model.set_onsite(site, -D*Sz**2)
    model.add_exchange(site, site, [1], [[-1, 0, 0], [0, 1, 0], [0, 0, -1]])
    return glc.ising(model, axes=[[0, 0, 1]], order=order, algorithm="sites", auxiliary_field=field)

# The threads share GLC's memory limit. With eight, these expansions do not fit.
data["Néel"] = {}
for D in (0.3, 0.31, 0.32, 0.33, 0.4, 0.6, 0.7, 0.8, 0.9, 1):
    calc = neel(D, order=18)
    calc.add_observable("moment", glc.spin("z"))
    result = calc.run(threads=4)
    data["Néel"][D] = {"energy": result.energy.coefficients,
                       "moment": result.expectation("moment").coefficients}

data["holon-spinon gap"] = {}
for D in (0.3, 0.5, 0.7, 0.9, 1):
    calc = neel(D, order=14)
    calc.add_excitations()
    result = calc.run(threads=4)
    data["holon-spinon gap"][D] = result.band_series([0]).coefficients
    if D == 1:  # q from -π/2 to π/2
        data["holon-spinon band"] = [result.band_series([k/40]).coefficients
                                     for k in range(-10, 11)]

calc = neel(0, order=14, field=1)
calc.add_excitations()
data["staggered-field gap"] = calc.run(threads=4).band_series([0]).coefficients

with open("result.json", "w") as f:
    json.dump(data, f)
