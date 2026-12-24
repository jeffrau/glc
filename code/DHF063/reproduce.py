"""Toric code in a transverse field, via the square compass dual of Eq. (3)."""
import json
import glc

cell = glc.unit_cell([1, 0], [0, 1])
a = cell.add_site([0, 0])
model = glc.model(cell, spin=0.5)
# Pauli operators. The horizontal zz term is H0 and the vertical xx term carries t.
model.add_exchange(a, a, [1, 0], [[0, 0, 0], [0, 0, 0], [0, 0, -4]])
v = model.add_exchange(a, a, [0, 1], [[-4, 0, 0], [0, 0, 0], [0, 0, 0]])
# Order ten exceeds the default 100,000 connected site sets.
calc = glc.ising(model, axes=[[0, 0, 1]], order=10, algorithm="sites",
                 arithmetic="rational", limits=dict(max_clusters=400_000))
calc.add_observable("vertical", glc.bond_energy(v))  # dE/dt by Hellmann–Feynman.
# One compass spin flip creates two adjacent defects on the dual lattice.
calc.add_excitations(momenta=[[0, 0], ["1/2", 0], [0, "1/2"]])
result = calc.run(threads=8)

with open("result.json", "w") as f:
    json.dump(result.to_dict(), f, allow_nan=False)
