"""Jimbo, Kedem, Kojima, Konno and Miwa, hep-th/9411112, Appendix B.1. XXZ chain with a free end.

    H = Σ_{k≥1} [ (σᶻ_{k+1} σᶻ_k + 1)/2 - 2ε (σ⁺_{k+1} σ⁻_k + σ⁻_{k+1} σ⁺_k) ]
on a semi-infinite chain. The ground state is expanded in ε about the Néel state |φ> with
the first spin down, through order ε³. The paper writes it in paths |f1, f2, ...>, where
spins f and f+1 are parallel for every f in the list and all other neighbours are antiparallel.
"""
import json
import numpy as np
import glc

# Terms of Eqs. (B.3)-(B.5). A sum over k, l and m is represented by its first path.
terms = [(2,), (3, 1),                                            # order 1
         (4,), (5, 1), (5, 3, 2), (6, 4, 3, 1),                   # new at order 2
         (6,), (4, 2), (5, 3), (7, 1), (4, 3, 1), (7, 3, 2),      # new at order 3
         (7, 5, 4), (5, 4, 2, 1), (8, 6, 5, 1), (8, 4, 3, 1),
         (8, 6, 5, 3, 2), (9, 7, 6, 4, 3, 1)]

# The farthest term flips spins 8 and 9. Ten spins can flip and the rest stay in the Néel state.
length = 10

def flips(path):
    """Paths obtained by flipping one antiparallel pair of spins k and k+1.

    The bonds on either side, k-1 and k+1, change between parallel and antiparallel.
    There is no bond 0."""
    return [path ^ ({k - 1, k + 1} - {0}) for k in range(1, length) if k not in path]

# Three flips from the Néel state reach every path that matters at third order.
paths = {frozenset()}
for _ in range(3):
    paths |= {new for path in paths for new in flips(path)}
paths = sorted(paths, key=sorted)
index = {path: i for i, path in enumerate(paths)}

H0 = np.diag([len(path) for path in paths])  # Each parallel pair costs an energy of 1.
V = np.zeros(H0.shape)
for path in paths:
    for new in flips(path):
        if new in index:
            V[index[new], index[path]] = -2

# The whole chain is one GLC site. The operator (|Y><φ| + |φ><Y|)/2 has the expectation
# value c_Y c_φ/<ψ|ψ>, where c_Y is the amplitude of path Y in the ground state ψ.
data = {}
for term in [()] + terms:
    projector = np.zeros(H0.shape)
    Y, neel = index[frozenset(term)], index[frozenset()]
    projector[Y, neel] += 1/2
    projector[neel, Y] += 1/2
    model = glc.model()
    chain = model.add_local(H0.tolist(), {"projector": projector.tolist()}, v=V.tolist())
    calc = glc.local_product(model, order=3)
    calc.add_observable("projector", glc.operator(chain, "projector"))
    data[",".join(map(str, term))] = calc.run().expectation("projector", per="cell").coefficients

with open("result.json", "w") as f:
    json.dump(data, f)
