"""Oitmaa, Hamer and Zheng, Series Expansion Methods (Cambridge, 2006), Chapter 11.

Random-bond Ising model on the simple cubic lattice, Sec. 11.1, with σ_i = ±1,
    H = -Σ_<ij> J_ij σ_i σ_j,  J_ij = J with probability p and -J with probability 1 - p.
The book averages ln Z and the susceptibilities over the bonds. compare.py does this from ln Z
and the correlations of open boxes, solved here for each choice of the signs of the bonds, and
from ln Z of the lattice with every J_ij = J.

Ising model with J_ij = J on the square lattice and on its rectangles, Sec. 11.2.1.

Transverse-field Ising chain, Eq. (11.36), in Pauli matrices σ = 2S,
    H = Σ_i (1 - σᶻ_i)/4 + λ Σ_i σˣ_i σˣ_{i+1}.
Ground-state energy and hopping of one flipped spin through λ⁴. The constant is added in
compare.py.
"""
import json
from itertools import combinations, product
from math import prod
import glc

def ising_box(shape, signs=None):
    """Open box of Ising spins with J = 1. signs[i, j] = -1 reverses a bond."""
    points = list(product(*map(range, shape)))
    bonds = [(i, j) for i, j in combinations(range(len(points)), 2)
             if sum(abs(a - b) for a, b in zip(points[i], points[j])) == 1]
    cell = glc.unit_cell([len(points)])  # all spins in one cell, with no bonds between cells
    spins = [cell.add_site([i]) for i in range(len(points))]
    model = glc.model(cell, spin=0.5)
    for i, j in bonds:
        sign = (signs or {}).get((i, j), 1)
        model.add_exchange(spins[i], spins[j], [0], [[0, 0, 0], [0, 0, 0], [0, 0, -4*sign]])
    return model, bonds

def sign_choices(shape):
    """All choices of the signs of the bonds that differ by more than the reversal of some spins."""
    # Reversing spin i changes the signs of all its bonds. This makes one bond from each spin
    # to an earlier one positive. The others take both signs.
    bonds = ising_box(shape)[1]
    fixed = [next(bond for bond in bonds if bond[1] == j) for j in range(1, prod(shape))]
    free = [bond for bond in bonds if bond not in fixed]
    return [dict(zip(free, choice)) for choice in product([1, -1], repeat=len(free))]

def log_partition(model):
    calc = glc.high_temperature(model, order=10, algorithm="abstract_graphs", arithmetic="rational")
    return calc.run(threads=8).log_partition(per="cell").coefficients

data = {"correlations": [], "log_partition": [], "rectangles": []}

# <σ_i σ_j> in powers of βJ. The square of a correlation, for the spin glass, needs β⁹ in the
# two smallest boxes. The susceptibility needs β⁷.
for shape, order in [((2, 1, 1), 9), ((2, 2, 1), 9), ((2, 3, 1), 7), ((2, 2, 2), 7)]:
    n = prod(shape)
    sigma = {str(i): glc.spin("z", weights=[2*(i == j) for j in range(n)]) for i in range(n)}
    for signs in sign_choices(shape):
        model, bonds = ising_box(shape, signs)
        calc = glc.high_temperature(model, order=order, algorithm="abstract_graphs",
                                    arithmetic="rational")
        calc.add_static_structure_factor(sigma)
        result = calc.run()
        data["correlations"].append({
            "shape": shape,
            "bonds": [[i, j, signs.get((i, j), 1)] for i, j in bonds],
            "series": [[i, j, [c.real for c in result.connected_correlation(str(i), str(j), [0])]]
                       for i, j in combinations(range(n), 2)]})

# ln Z in powers of βJ, in all boxes that hold two squares, or a square and a loop of six bonds,
# with a common bond. The last box has 512 choices of the signs, which take a minute or two.
for shape in [(2, 2, 1), (2, 3, 1), (2, 2, 2), (2, 4, 1), (3, 3, 1), (2, 2, 3)]:
    for signs in sign_choices(shape):
        model, bonds = ising_box(shape, signs)
        data["log_partition"].append({
            "shape": shape,
            "bonds": [[i, j, signs.get((i, j), 1)] for i, j in bonds],
            "series": log_partition(model)})

# ln Z with every J_ij = J, for the infinite lattices per spin and for whole rectangles.
for name, dimension in [("square", 2), ("simple cubic", 3)]:
    cell = glc.unit_cell(*[[int(i == j) for i in range(dimension)] for j in range(dimension)])
    cell.add_site([0]*dimension)
    model = glc.model(cell, spin=0.5)
    model.add_exchange(glc.neighbours(cell), [[0, 0, 0], [0, 0, 0], [0, 0, -4]])
    data[name] = log_partition(model)
for shape in [(2, 2), (2, 3), (2, 4), (3, 3), (2, 5), (3, 4)]:  # up to a perimeter of 10
    data["rectangles"].append([shape, log_partition(ising_box(shape)[0])])

# Transverse-field chain: a ring of five sites, an open chain of five and the infinite chain.
for name, n, bonds in [("ring", 5, 5), ("open", 5, 4), ("infinite", 1, 1)]:
    cell = glc.unit_cell([n])
    spins = [cell.add_site([i]) for i in range(n)]
    model = glc.model(cell, spin=0.5, field=[0, 0, "1/2"])  # the field term is -h·S
    for i in range(bonds):
        model.add_exchange(spins[i], spins[(i+1) % n], [int(n == 1)], [[4, 0, 0], [0, 0, 0], [0, 0, 0]])
    calc = glc.ising(model, order=4, axes=[[0, 0, 1]]*n, arithmetic="rational")
    calc.add_excitations()
    result = calc.run()
    data[name] = {"energy": result.energy_per_cell.coefficients,
                  "hopping": [[i, j, r[0], [c.real for c in series]]
                              for (i, j, r), series in result.hopping.items()]}

with open("result.json", "w") as f:
    json.dump(data, f, default=str)  # exact fractions become strings
