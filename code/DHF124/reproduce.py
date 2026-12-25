"""Brehmer, Mikeska, Müller, Nagaosa and Uchida, Phys. Rev. B 60, 329 (1999), cond-mat/9812379.

Two-leg spin-1/2 ladder with ring exchange, Eq. (3),
    H = Σ_n {S_1n·S_2n + J_leg (S_1n·S_1,n+1 + S_2n·S_2,n+1)} + H_ring.
By Eqs. (1) and (2) the ring exchange adds J_ring to the coupling on the rungs, J_ring/2 to
the coupling on the legs, J_ring/2 on both diagonals and the biquadratic terms
    2 J_ring [(S_1n·S_2n)(S_1,n+1·S_2,n+1) + (S_1n·S_1,n+1)(S_2n·S_2,n+1)
              - (S_1n·S_2,n+1)(S_2n·S_1,n+1)].
Energy of one triplet through third order in J_leg and J_ring about isolated rungs.
"""
import json
from itertools import product
import numpy as np
import glc

half = [np.array([[0, 1], [1, 0]])/2, np.array([[0, -1j], [1j, 0]])/2, np.array([[1, 0], [0, -1]])/2]

def spin(n):
    """Components of spin n = 0, 1, 2, 3 on the 16 states of two neighbouring rungs."""
    return [np.kron(np.kron(np.eye(2**n), s), np.eye(2**(3 - n))) for s in half]

def dot(A, B):
    return sum(a @ b for a, b in zip(A, B)).real

S1, S2, T1, T2 = [spin(n) for n in range(4)]  # S on rung n, T on rung n+1, legs 1 and 2
legs = dot(S1, T1) + dot(S2, T2)
diagonals = dot(S1, T2) + dot(S2, T1)
biquadratic = dot(S1, S2) @ dot(T1, T2) + dot(S1, T1) @ dot(S2, T2) - dot(S1, T2) @ dot(S2, T1)

rung = sum(np.kron(s, s) for s in half).real  # S_1n·S_2n on the four states of one rung

# Operators |a〉〈b| on a rung. Products of two of them make up any coupling of two rungs.
units = {f"{a}{b}": [[int((m, n) == (a, b)) for n in range(4)] for m in range(4)]
         for a, b in product(range(4), repeat=2)}

data = []
# Four ratios of the couplings separate the four terms of third order.
for J_leg, J_ring in [(1, 0), (0, 1), (1, 1), (1, -1)]:
    coupling = J_leg*legs + J_ring*(legs/2 + diagonals/2 + 2*biquadratic)
    model = glc.model()  # a chain with one rung per cell
    # The first matrix is the unperturbed rung. v belongs to the perturbation.
    site = model.add_local(rung.tolist(), units, v=(J_ring*rung).tolist())
    for a, b, c, d in product(range(4), repeat=4):
        if coupling[4*a + b, 4*c + d]:
            model.add_product(site, f"{a}{c}", site, f"{b}{d}", [1], coupling[4*a + b, 4*c + d])

    calc = glc.local_product(model, order=3)
    calc.add_excitations()
    # The three triplet states are equivalent. Keep the hopping of the first.
    hopping = [[shift[0], [c.real for c in series]]
               for (i, j, shift), series in calc.run().hopping.items() if i == j == 0]
    data.append({"leg": J_leg, "ring": J_ring, "hopping": hopping})

with open("result.json", "w") as f:
    json.dump(data, f)
