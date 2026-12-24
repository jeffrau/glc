import json, glc
outputs = {}
"""Square spin-1 antiferromagnet, J = 1. Easy-axis expansion in transverse exchange."""

# Equal intervals on Γ → (π,0) → (π/2,π/2) → Γ in reciprocal lattice units.
path = ([[i/20, 0] for i in range(10)]
        + [[0.5-i/40, i/40] for i in range(10)]
        + [[0.25-i/40, 0.25-i/40] for i in range(11)])
cell = glc.unit_cell([1, 0], [0, 1])
a = cell.add_site([0, 0])
_, _, z = glc.spin_components()
data = {}
for D in (0, 0.1, 0.2, 0.5, 1, 2, 5):
    model = glc.model(cell, spin=1)
    model.set_onsite(a, -D*z**2)
    # Rotate one sublattice by π around y. The staggered z moment becomes uniform.
    model.add_exchange(glc.neighbours(cell), [[-1, 0, 0], [0, 1, 0], [0, 0, -1]])
    calc = glc.ising(model, axes=[[0, 0, 1]], order=12, algorithm="sites", symmetry=True)
    calc.add_observable("moment", glc.spin("z"))
    r = calc.run(threads=8)
    data[str(D)] = dict(energy=r.energy.coefficients, moment=r.expectation("moment").coefficients)
    if D:
        calc = glc.ising(model, axes=[[0, 0, 1]], order=11, algorithm="sites", symmetry=True)
        calc.add_excitations()
        r = calc.run(threads=8)
        data[str(D)]["magnon"] = [r.band_series(q).coefficients for q in (path if D == 1 else [[0, 0]])]

outputs["base"] = data

"""Planar Néel reference with x the hard axis. Eqs. (8)–(10), Fig. 10."""

x, _, _ = glc.spin_components()
cell = glc.unit_cell([1, 0], [0, 1])
a = cell.add_site([0, 0])
# Γ → (π,0) → (π,π) → Γ. Rotating about y preserves the transverse y momentum.
path = ([[k/20, 0] for k in range(10)] + [[0.5, k/20] for k in range(10)]
        + [[0.5-k/20, 0.5-k/20] for k in range(11)])
planar = {}
for D in (-1, -5):
    model = glc.model(cell, spin=1)
    model.set_onsite(a, -D*x**2)
    model.add_exchange(glc.neighbours(cell), [[-1, 0, 0], [0, 1, 0], [0, 0, -1]])
    calc = glc.ising(model, axes=[[0, 0, 1]], order=10, algorithm="sites", symmetry=True)
    calc.add_excitations()
    r = calc.run(threads=10)
    planar[str(D)] = [r.band_series(q).coefficients for q in path]

outputs["plane"] = planar

with open("result.json", "w") as f:
    json.dump(outputs, f, default=str, allow_nan=False)
