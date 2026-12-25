"""Coester, Joshi, Vojta and Schmidt, Phys. Rev. B 94, 125109 (2016).

Two spin-1/2 models on the hypercubic lattice in d = 1, 2 and 3 dimensions.
Coupled Heisenberg dimers (CDHM), Eq. (1) with K¹¹ = K²² = K and J = 1,
    H = J Σ_i S_i1·S_i2 + K Σ_<ij> (S_i1·S_j1 + S_i2·S_j2),
expanded in k = K/J about singlets on the dimers.
Transverse-field Ising model (TFIM), Eq. (3) with h = 1,
    H = -h Σ_i σˣ_i - J Σ_<ij> σᶻ_i σᶻ_j,
expanded in k = J/h about the polarized state. σ = 2S.
"""
import json
import glc

data = {}
for d in [1, 2, 3]:
    steps = [[int(i == j) for j in range(d)] for i in range(d)]
    # In three dimensions there are more than the default limit of 100,000 clusters.
    limits = {"max_clusters": 4_000_000}

    # Coupled dimers. Both spins of a dimer sit at the same lattice point.
    cell = glc.unit_cell(*steps)
    a, b = cell.add_site([0]*d), cell.add_site([0]*d)
    model = glc.model(cell, spin=0.5)
    model.add_exchange(a, b, [0]*d, 1)
    for step in steps:
        model.add_exchange(a, a, step, 1)
        model.add_exchange(b, b, step, 1)
    calc = glc.local_product(model, blocks=[[a, b]], order=9, limits=limits)
    energy = calc.run(threads=8).energy_per_cell
    # The gap is at Q = (π, ..., π). The paper goes to order 9, which is done here for d = 1
    # and 2 only.
    calc = glc.local_product(model, blocks=[[a, b]], order=9 if d < 3 else 8, limits=limits)
    calc.add_excitations()
    triplet, = calc.run(threads=8).branches([1/2]*d)
    data[f"CDHM_d{d}"] = {"energy": energy.coefficients, "gap": triplet.energy.coefficients}

    # Transverse-field Ising model. The gap is at zero momentum.
    cell = glc.unit_cell(*steps)
    cell.add_site([0]*d)
    model = glc.model(cell, spin=0.5, field=[2, 0, 0])
    model.add_exchange(glc.neighbours(cell), [[0, 0, 0], [0, 0, 0], [0, 0, -4]])
    calc = glc.high_field(model, order=9, symmetry=True, limits=limits)
    calc.add_excitations()
    result = calc.run(threads=8)
    data[f"TFIM_d{d}"] = {"energy": result.energy.coefficients,
                          "gap": result.band_series([0]*d).coefficients}

# A closed ring of six dimers, to examine the energy of the coupled dimers in d = 3.
cell = glc.unit_cell([12])
ring = [(cell.add_site([i]), cell.add_site([i])) for i in range(6)]
model = glc.model(cell, spin=0.5)
for i, (a, b) in enumerate(ring):
    model.add_exchange(a, b, [0], 1)
    model.add_exchange(a, ring[(i+1) % 6][0], [0], 1)
    model.add_exchange(b, ring[(i+1) % 6][1], [0], 1)
result = glc.local_product(model, blocks=ring, order=7).run()
data["ring"] = result.energy_per_cell.coefficients

with open("result.json", "w") as f:
    json.dump(data, f)
