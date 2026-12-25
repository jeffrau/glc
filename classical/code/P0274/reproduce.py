"""Okamoto, Oguchi and Ueno, Prog. Theor. Phys. 67, 689 (1982), Eqs. (3) and (4).

Random Ising models on hypercubic lattices, with nearest neighbours,
    H = -(1/2) Σ_<ij> J_ij σ_i σ_j,  J_ij = J_A or -J_A,  σ = ±1,  x = tanh(J_A/2kT).
In the bond model each bond is J_A with probability c_A and -J_A with probability c_B = 1 - c_A.
In the site model each atom is A or B with these probabilities, and J_AA = J_AB = -J_BB = J_A.

GLC gives the correlations <σ_i σ_j> on small open boxes for fixed signs of the bonds,
in powers of K = J_A/2kT. The average over the disorder and the sum over boxes that
gives the lattice are in compare.py.
"""
import json
from itertools import combinations, product
import glc

# Sides of each box and the order in K. These boxes give the lattice through
# x⁹ in two dimensions and x⁷ in three to six dimensions.
boxes = {"2": 9, "22": 9, "23": 9, "24": 9, "33": 9, "222": 7}

data = {}
for name, order in boxes.items():
    points = list(product(*[range(int(side)) for side in name]))
    sites = range(len(points))
    bonds = [(i, j) for i, j in combinations(sites, 2)
             if sum(abs(a - b) for a, b in zip(points[i], points[j])) == 1]
    # Reversing σ_i reverses the signs of the bonds at i. This makes one bond to each
    # site from an earlier one positive. Only the signs of the other bonds matter.
    fixed = [next(b for b in bonds if b[1] == j) for j in sites[1:]]
    free = [b for b in bonds if b not in fixed]

    runs = []
    for signs in product([1, -1], repeat=len(free)):
        sign = dict.fromkeys(fixed, 1) | dict(zip(free, signs))
        model = glc.model()
        spins = [model.add_spin(glc.classical_ising()) for _ in sites]
        for i, j in bonds:
            model.add_exchange(spins[i], spins[j], [0], -sign[i, j])
        calc = glc.high_temperature(model, order=order)
        calc.add_static_structure_factor(
            {f"σ{i}": glc.spin("z", weights=[int(i == j) for j in sites]) for i in sites})
        result = calc.run(threads=8)
        runs.append({"signs": [sign[b] for b in bonds],
                     "correlations": [[result.connected_correlation(f"σ{i}", f"σ{j}", [0])[n].real
                                       for i, j in combinations(sites, 2)] for n in range(order + 1)]})
    data[name] = {"bonds": bonds, "runs": runs}

with open("result.json", "w") as f:
    json.dump(data, f)
