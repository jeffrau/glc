import json, glc
outputs = {}

cell = glc.unit_cell([1, 0], [0, 1])
cell.add_site([0, 0])
model = glc.model(cell, spin=0.5, field=[1, 0, 0])
model.add_exchange(glc.neighbours(cell), [[0, 0, 0], [0, 0, 0], [0, 0, -1]])
# The rectangle expansion adds the transverse field to the z-polarized vacuum.
calc = glc.ising(model, axes=[[0, 0, 1]], order=14, algorithm="rectangles", symmetry=False)
calc.add_observable("mz", glc.spin("z"))
data = dict(energy=calc.run(threads=3).energy.coefficients)

outputs["base"] = data

cell = glc.unit_cell([1,0,0], [0,1,0], [0,0,2], dimension=2)
cell.add_site([0,0,0])
# The paper uses Pauli matrices with J = 1/2, so σ = 2S gives −2 Sz Sz and −2h Sx.
model = glc.model(cell, spin=0.5, field=[2,0,0])
model.add_exchange(glc.neighbours(cell), [[0,0,0], [0,0,0], [0,0,-2]])

axes = [[0,0,1]]
calc = glc.ising(model, axes=axes, order=12, symmetry=True)
calc.add_excitations()
r = calc.run(threads=8)
# The appendices give individual directed hopping amplitudes in lattice units.
hops = [[i,j,[z.real for z in terms]] for (_,_,(i,j,_)),terms in r.hopping.items()]
data = dict(gap=r.band_series([0,0]).coefficients, hopping=hops)

outputs["ising"] = data

cell = glc.unit_cell([1,0,0], [0,1,0], [0,0,2], dimension=2)
cell.add_site([0,0,0])
# The paper uses Pauli matrices with J = 1/2, so σ = 2S gives −2 Sz Sz and −2h Sx.
model = glc.model(cell, spin=0.5, field=[2,0,0])
model.add_exchange(glc.neighbours(cell), [[0,0,0], [0,0,0], [0,0,-2]])

# The 64 MiB cache evicts boundary calculations at high order. Retain them across embeddings.
limits = dict(kernel_cache_bytes=1024**3)
calc = glc.ising(model, axes=[[0,0,1]], order=10, symmetry=True,
                 limits=limits)
# Adjacent flips cost six broken bonds, compared with eight for separated flips.
q = [[0,0], [0.5,0], [0.5,0.5], [0.25,0.25], [0.25,0]]  # Γ, X, M and two intermediate points in reciprocal lattice units.
calc.add_isolated_pair(bare_energy=6, momenta=q)
r = calc.run(threads=16)
data = r["isolated_pair"]  # Both orientations, their hopping matrix and the energy poles.

outputs["ising-pair"] = data

# Rotating one sublattice by π around x gives a uniform vacuum, Eq. (6).
cell = glc.unit_cell([1,0,0], [0,1,0], [0,0,2], dimension=2)
cell.add_site([0,0,0])
model = glc.model(cell, spin=0.5)
model.add_exchange(glc.neighbours(cell), [[2,0,0], [0,-2,0], [0,0,-2]])

axes = [[0,0,1]]
# The energy series in Eq. (32) is per bond. There are two per site.
energy = glc.ising(model, axes=axes, order=10, algorithm="sites", symmetry=True)
e0 = energy.run(threads=8).energy.coefficients
calc = glc.ising(model, axes=axes, order=8, algorithm="sites", symmetry=True)
calc.add_excitations()
r = calc.run(threads=8)
# The appendices give individual directed hopping amplitudes in lattice units.
hops = [[i,j,[z.real for z in terms]] for (_,_,(i,j,_)),terms in r.hopping.items()]
data = dict(gap=r.band_series([0,0]).coefficients, hopping=hops, energy_per_site=e0)

outputs["xxz"] = data

# Rotating one sublattice by π around x gives a uniform vacuum, Eq. (6).
cell = glc.unit_cell([1,0,0], [0,1,0], [0,0,2], dimension=2)
cell.add_site([0,0,0])
model = glc.model(cell, spin=0.5)
model.add_exchange(glc.neighbours(cell), [[2,0,0], [0,-2,0], [0,0,-2]])

# Order six already visits 9,292 clusters. Allow the larger eighth-order inventory.
limits = dict(max_clusters=500_000)
calc = glc.ising(model, axes=[[0,0,1]], order=8, symmetry=True,
                 limits=limits)
# Adjacent flips cost six broken bonds, compared with eight for separated flips.
q = [[0,0], [0.5,0], [0.5,0.5], [0.25,0.25], [0.25,0]]  # Γ, X, M and two intermediate points in reciprocal lattice units.
calc.add_isolated_pair(bare_energy=6, momenta=q)
r = calc.run(threads=16)
data = r["isolated_pair"]  # Both orientations, their hopping matrix and the energy poles.

outputs["xxz-pair"] = data

with open("result.json", "w") as f:
    json.dump(outputs, f, default=str, allow_nan=False)
