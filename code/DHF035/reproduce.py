import json, glc
outputs = {}
"""Triangular transverse Ising model, Table I. Expand about the polarized state."""
from math import sqrt

cell = glc.unit_cell([1,0,0], [0.5,sqrt(3)/2,0], [0,0,2], dimension=2, coordinates="fractional")
cell.add_site([0,0,0])
# Γ, K and M in reciprocal lattice units, in the column order of Table I.
q = [[0,0], [2/3,1/3], [0.5,0.5]]

# Pauli exchange and field have factors of four and two. The probes measure spin.
model = glc.model(cell, spin=0.5, field=[0,0,2])
model.add_exchange(glc.neighbours(cell), [[-4,0,0], [0,0,0], [0,0,0]])
# Order ten needs more than the default 100,000 symmetry representatives.
calc = glc.high_field(model, order=10, symmetry=True, limits=dict(max_clusters=3_000_000))
calc.add_excitations(momenta=q)
calc.add_dynamical_structure_factor({"x": glc.spin("x"), "y": glc.spin("y")})
# Keep the twelve workers of the order-nine timing for comparison.
r = calc.run(threads=12)
data = dict(energy=[r.band_series(k).coefficients for k in q],
            weights=[[r.one_particle_weight(axis, momentum=k).coefficients for axis in ("x", "y")]
                     for k in q],
            clusters=r["cluster_count"], orbits=r["cluster_orbits"], states=r["largest_cluster_states"])

outputs["field10"] = data

"""Ordered triangular Ising dispersion in the inverse coupling, Table I."""
from math import sqrt

cell = glc.unit_cell([1,0,0], [0.5,sqrt(3)/2,0], [0,0,2], dimension=2, coordinates="fractional")
cell.add_site([0,0,0])
# Γ, K and M in reciprocal lattice units, in the column order of Table I.
q = [[0,0], [2/3,1/3], [0.5,0.5]]

# Rotate the Ising axis to z. Dividing by the exchange leaves a transverse field x = 1/λ.
model = glc.model(cell, spin=0.5, field=[2,0,0])
model.add_exchange(glc.neighbours(cell), [[0,0,0], [0,0,0], [0,0,-4]])
# The order-12 run kept 21,400 clusters. Allow for additional triangular supports before pruning.
calc = glc.ising(model, axes=[[0,0,1]], order=16, algorithm="sites", symmetry=True, limits=dict(max_clusters=1_500_000))
calc.add_excitations()
r = calc.run(threads=3)
data = [r.band_series(k).coefficients for k in q]

outputs["sites16"] = data

with open("result.json", "w") as f:
    json.dump(outputs, f, default=str, allow_nan=False)
