"""Hörmann and Schmidt, SciPost Phys. 15, 097 (2023). Square lattice, Eq. (83),

    H = -¼ Σ_<ν,ν'> σᶻ_ν σᶻ_ν' + h Σ_ν σˣ_ν.
Expanded in h about the ferromagnetic state. Energies at zero momentum of
  1. a single flipped spin, through h²⁴ as in Eq. (91)
  2. the bound states of two flipped spins, through h¹⁰. Eq. (92) goes to h²².
"""
import json
import glc

cell = glc.unit_cell([1, 0], [0, 1])
cell.add_site([0, 0])
# σ = 2S, and the field enters as -field·S.
model = glc.model(cell, spin=0.5, field=[-2, 0, 0])
model.add_exchange(glc.neighbours(cell), [[0, 0, 0], [0, 0, 0], [0, 0, -1]])
up = [[0, 0, 1]]

# 1. Expand in connected clusters of sites, 325,737 of them up to symmetry. The default limit
# is 100,000. Clusters that give the same answer are solved once, which needs about 0.7 GB.
calc = glc.ising(model, axes=up, order=24, algorithm="sites", symmetry=True,
                 limits={"max_clusters": 3_000_000, "kernel_cache_bytes": 2 * 1024**3})
calc.add_excitations()
gap = calc.run(threads=8).band_series([0, 0]).coefficients

# 2. A flipped spin breaks four bonds and costs 2. Two neighbours break six bonds and cost 3,
# below the 4 of a distant pair. The pair can lie along x or y, which gives two bound states.
calc = glc.ising(model, axes=up, order=10, symmetry=True)
calc.add_isolated_pair(bare_energy=3, momenta=[[0, 0]])
point = calc.run(threads=8).isolated_pair_series()[0]
pairs = [pole.energy.coefficients for pole in point.poles]

with open("result.json", "w") as f:
    json.dump({"gap": gap, "pairs": pairs}, f)
