"""Singh, Phys. Rev. B 53, 11582 (1996), Eq. (2) and Tables I and II.

Antiferromagnetic chain near the Ising limit, Eq. (1) with J = 1,
    H = Σ_i [Sᶻ_i Sᶻ_{i+1} + λ (Sˣ_i Sˣ_{i+1} + Sʸ_i Sʸ_{i+1})],
expanded in λ. Two kinds of excitation:
  1. the spinon of the spin-1/2 chain, a domain wall between the two Néel states
  2. the magnon of the spin-1 and spin-3/2 chains, a spin flip in one Néel state.
     For spin 1 the paper adds the staggered field (1 - λ) Σ_i (-1)ⁱ Sᶻ_i, Eq. (6).
"""
import json
import numpy as np
import glc

data = {}

# 1. Spinon. Describe the spin-1/2 chain by its bonds. A bond with parallel spins holds
# a wall and costs 1/2 more than an antiparallel bond. The term
#     λ (Sˣ_i Sˣ_{i+1} + Sʸ_i Sʸ_{i+1}) = (λ/2) (S⁺_i S⁻_{i+1} + S⁻_i S⁺_{i+1})
# flips both spins of an antiparallel bond, which changes the bond on either side:
#     (λ/2) X_{j-1} P_j X_{j+1},
# where X creates or removes a wall and P = 1 on a bond without one. Take two bonds
# per cell, so that each such term joins two neighbouring cells.
X, P, one = np.array([[0, 1], [1, 0]]), np.diag([1, 0]), np.eye(2)
model = glc.model()
cell = model.add_local(np.diag([0, 1/2, 1/2, 1]).tolist(), {
    "X1": np.kron(X, one).tolist(), "X1 P2": np.kron(X, P).tolist(),
    "X2": np.kron(one, X).tolist(), "P1 X2": np.kron(P, X).tolist()})
model.add_product(cell, "X1 P2", cell, "X1", [1], 1/2)
model.add_product(cell, "X2", cell, "P1 X2", [1], 1/2)
calc = glc.local_product(model, order=12)
calc.add_excitations(levels=[[1, 2]])  # one wall, on the second or the first bond
result = calc.run()
# A wall moves by whole cells, and the two positions in the cell are equivalent.
data["spinon"] = [[shift[0], [c.real for c in series]]
                  for (i, j, shift), series in result.hopping.items() if i == j == 0]

# 2. Magnons. The two sublattices give two equivalent magnons. Keep the hopping of one.
cell = glc.unit_cell([2])
cell.add_site([0])
cell.add_site([1])
for name, spin, order, field in [("neel_chain_2", 1, 10, 1), ("neel_chain_3", 3/2, 8, 0)]:
    model = glc.model(cell, spin=spin)
    model.add_exchange(glc.neighbours(cell), 1)
    # The field in Eq. (6) favours down spins on even sites. It is an auxiliary field:
    # GLC multiplies it by 1 - λ.
    calc = glc.ising(model, axes=[[0, 0, -1], [0, 0, 1]], order=order, auxiliary_field=field,
                     algorithm="sites")
    calc.add_excitations()
    data[name] = [[shift[0], [c.real for c in series]]
                  for (i, j, shift), series in calc.run().hopping.items() if i == j == 0]

with open("result.json", "w") as f:
    json.dump(data, f)
