"""Singh and Elstner, Phys. Rev. Lett. 81, 4732 (1998), Tables I and II.

Two triangular layers of spins 1/2, with the sites of layer B on top of those of layer A, Eq. (1),
    H = J⊥ Σ_i S_Ai·S_Bi + J Σ_<ij> (S_Ai·S_Aj + S_Bi·S_Bj).
Triplet energy E(q) and susceptibility χ(q) in powers of λ = J/J⊥, at q = 0 and at the
ordering wavevector of the triangular antiferromagnet, Q_AF = (4π/3) e1.
"""
import json
from math import sqrt
import glc

cell = glc.unit_cell([1, 0], [-1/2, sqrt(3)/2])  # e1 and e2 of the paper
a, b = cell.add_site([0, 0]), cell.add_site([0, 0])
model = glc.model(cell, spin=0.5)
model.add_exchange(a, b, [0, 0], 1)
for spin in (a, b):
    for shift in ([1, 0], [0, 1], [1, 1]):
        model.add_exchange(spin, spin, shift, 1)

# Q·e1 = 4π/3 and Q·e2 = -2π/3, in units of 2π.
momenta = {"zero": [0, 0], "af": [2/3, -1/3]}
data = {}

# Expand about singlets on the vertical bonds. The rest of the exchange is multiplied by λ.
# This algorithm solves each graph of coupled dimers once, however often it occurs on the lattice.
calc = glc.local_product(model, blocks=[[a, b]], order=9, algorithm="abstract_graphs")
calc.add_excitations()
result = calc.run(threads=8)
for name, q in momenta.items():
    triplet, = result.branches(q)
    data[f"gap_{name}"] = triplet.energy.coefficients

# Response to a field exp(iq·R) along z, with opposite signs on the two layers.
odd = glc.spin("z", weights=[1, -1])

# The fastest algorithm takes q = 0 but not Q_AF, because it needs exp(iq·R) = ±1 in every cell.
# At order 9 it has more clusters than the default limit of 100,000.
calc = glc.local_product(model, blocks=[[a, b]], order=9, algorithm="inverse_response",
                         limits={"max_clusters": 5_000_000})
calc.add_static_response(odd, wavevector=momenta["zero"])
data["chi_zero"] = calc.run(threads=8).static_response().susceptibility.coefficients

calc = glc.local_product(model, blocks=[[a, b]], order=7, algorithm="abstract_graphs")
calc.add_static_response(odd, wavevector=momenta["af"])
data["chi_af"] = calc.run(threads=8).static_response().susceptibility.coefficients

with open("result.json", "w") as f:
    json.dump(data, f)
