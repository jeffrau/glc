"""Domb, J. Phys. A 9, L17 (1976), Eq. (6). Ising spin glass on the face-centred cubic lattice.

    H = -Σ_<ij> J_ij σ_i σ_j,  σ = ±1,  J_ij = J or -J with equal probability.
ln Z is averaged over the signs and expanded in w = tanh(J/kT).

As in the paper, it is a sum over the star graphs that fit on the lattice. These do not fall apart when
one site is removed. A term survives the average only if it uses each bond an even number of times, so
a graph with n bonds starts at w²ⁿ. The eight star graphs with three to six bonds give the paper's
series through w¹². GLC gives ln Z of each in powers of K = J/kT for every choice of the signs.
"""
import json
from itertools import product
import glc
import glc.experimental as ex

square = [(0, 1), (1, 2), (2, 3), (0, 3)]
pentagon = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 4)]
graphs = {
    "triangle": [(0, 1), (1, 2), (0, 2)],
    "square": square,
    "pentagon": pentagon,
    "hexagon": [(0, 1), (1, 2), (2, 3), (3, 4), (4, 5), (0, 5)],
    "two triangles sharing a bond": square + [(0, 2)],
    "triangle and square sharing a bond": pentagon + [(0, 2)],
    "three two-bond paths between two sites": square + [(0, 4), (2, 4)],
    "tetrahedron": square + [(0, 2), (1, 3)],
}
data = {}
for name, bonds in graphs.items():
    n = 1 + max(max(bond) for bond in bonds)
    # Turning σ_i into -σ_i changes the sign of every bond at site i. This makes the first bond to each new
    # site positive, so only the signs of the other bonds matter.
    first = [next(bond for bond in bonds if bond[1] == j) for j in range(1, n)]
    others = [bond for bond in bonds if bond not in first]
    runs = []
    for signs in product([1, -1], repeat=len(others)):
        model = glc.model()
        spins = [model.add_spin(glc.classical_ising()) for _ in range(n)]
        for (i, j), sign in zip(first + others, [1]*len(first) + list(signs)):
            model.add_exchange(spins[i], spins[j], [0], -sign)
        calc = ex.renormalized_high_temperature(model, order=12, arithmetic="rational")
        runs.append([str(c) for c in calc.run().log_partition(per="cell").coefficients])
    data[name] = {"bonds": bonds, "log Z": runs}

with open("result.json", "w") as f:
    json.dump(data, f)
