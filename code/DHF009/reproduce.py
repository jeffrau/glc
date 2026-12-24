import json
outputs = {}
"""Square transverse-field Ising model, Eqs. (3), (11) and (15) at d = 2."""
import json

import glc

cell = glc.unit_cell([1, 0], [0, 1])
cell.add_site([0, 0])
model = glc.model(cell, spin=0.5, field=[2, 0, 0])  # σˣ = 2Sˣ.
j = [[0, 0, 0], [0, 0, 0], [0, 0, -4]]  # −σᶻσᶻ = −4 SᶻSᶻ.
model.add_exchange(glc.neighbours(cell), j)
calc = glc.high_field(model, order=8, symmetry=True)
calc.add_observable("mx", glc.spin("x"))  # Along the polarizing field.
calc.add_excitations(momenta=[[0, 0, 0], [0.25, 0, 0], [0.5, 0, 0]], evaluate_at=0.2)
result = calc.run(threads=2)
data = dict(energy=result.energy.coefficients,
            gap=result.band_series([0, 0, 0]).coefficients)  # Single flip at Γ.

outputs["base"] = data

"""Coester et al., coupled dimers on the simple cubic lattice. J = 1."""
import json
import glc

# Each vertex contains a strong dimer. Keep the two layers as distinct spins in one block.
dimer = glc.block()
top, bottom = dimer.add_spin(0.5), dimer.add_spin(0.5)
dimer.add_exchange(top, bottom, 1)

cell = glc.unit_cell([1, 0, 0], [0, 1, 0], [0, 0, 1])
model = glc.model(cell)
site = model.add_site(dimer)
# Orient the cubic links along +x, +y and +z.
edges = glc.neighbours(cell)
for spin in (site[top], site[bottom]):
    for edge in edges:
        model.add_exchange(spin, spin, edge.reversed().shift, 1)

# Count supports before bridge pruning. Order nine exceeds 600,000 in 3D.
calc = glc.local_product(model, order=9, limits=dict(max_clusters=4_000_000))
r = calc.run(threads=1)

outputs["cubic"] = dict(energy=r.energy_per_cell.coefficients, clusters=r['cluster_count'])

"""Coester et al., Eqs. (1), (10) and (14). Coupled Heisenberg dimers at J = 1."""
import json
import glc

data = {}
for d in (1, 2):
    steps = [[int(i == j) for j in range(d)] for i in range(d)]
    # A separate layer coordinate lets GLC recognize the lattice symmetries.
    cell = glc.unit_cell([1,0,0], [0,1,0], [0,0,3], dimension=d)
    a, b = cell.add_site([0,0,0]), cell.add_site([0,0,1])
    model = glc.model(cell, spin=0.5)
    model.add_exchange(a, b, [0]*d, 1)  # Each dimer starts in a singlet.
    for step in steps:
        for spin in (a, b):
            model.add_exchange(spin, spin, step, 1)  # Equal intralayer couplings K.

    # Store nonzero amplitudes to keep the ninth-order triplet waves small.
    calc = glc.local_product(model, blocks=[[a,b]], order=9, symmetry=True, wave_storage="sparse")
    calc.add_excitations()
    r = calc.run(threads=12)
    # The gap is at the antiferromagnetic wavevector (π,...,π).
    band = r.branches([0.5]*d)
    data[d] = dict(energy=r.energy_per_cell.coefficients, triplet=band)

outputs["dimers"] = data

"""Coester et al., Eqs. (3), (11) and (15). Ferromagnetic transverse Ising model."""
import json
import glc

data = {}
for d in (1, 2, 3):
    steps = [[int(i == j) for j in range(d)] for i in range(d)]
    cell = glc.unit_cell(*steps)
    cell.add_site([0]*d)
    # Pauli spins at h = 1. The transverse field is 2 Sx and each bond is -4 Sz Sz.
    model = glc.model(cell, spin=0.5, field=[2,0,0])
    model.add_exchange(glc.neighbours(cell), [[0,0,0], [0,0,0], [0,0,-4]])
    # The cubic lattice already has 499,454 clusters at order eight.
    limits = dict(max_clusters=4_000_000) if d == 3 else {}
    calc = glc.high_field(model, order=9, symmetry=True, limits=limits)
    calc.add_excitations()
    r = calc.run(threads=1)
    data[d] = dict(energy=r.energy.coefficients, gap=r.band_series([0]*d).coefficients)

outputs["ising"] = data

"""Coester et al., coupled dimers on the simple cubic lattice. J = 1."""
import json
import glc

steps = [[1,0,0],[0,1,0],[0,0,1]]
cell = glc.unit_cell(*steps)
a, b = cell.add_site([0,0,0]), cell.add_site([0,0,0])  # Two layers at each cube vertex.
model = glc.model(cell, spin=0.5)
model.add_exchange(a, b, [0,0,0], 1)
for spin in (a, b):
    for step in steps:
        model.add_exchange(spin, spin, step, 1)

# Storing only nonzero amplitudes reduces memory for the triplet.
# Order eight exceeds 600,000 supports before pruning on the cubic lattice.
calc = glc.local_product(model, blocks=[[a,b]], order=8, wave_storage="sparse",
                         limits=dict(max_clusters=2_000_000))
calc.add_excitations()
r = calc.run(threads=24)
band = r.branches([0.5]*3)  # Antiferromagnetic gap.

outputs["triplet"] = dict(energy=r.energy_per_cell.coefficients, triplet=band, clusters=r['cluster_count'])

with open("result.json", "w") as f:
    json.dump(outputs, f, allow_nan=False)
