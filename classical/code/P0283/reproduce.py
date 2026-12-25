"""Fisch and Harris, Phys. Rev. B 41, 11305 (1990), Tables I, II, IV, V and VI.

Random-anisotropy magnets in the limit of infinite anisotropy, Eq. (2),
    H = -J Σ_<ij> (n_i·n_j) S_i S_j,  S_i = ±1,
where every n_i is a fixed random unit vector with m components. For m = 1 this is the
Ising ferromagnet. The lattices are sc, fcc and simple hypercubic in d dimensions.

GLC does not average over random axes. It gives the high-temperature series, in powers of
K = J/T, from which compare.py builds the averages:
  - ln Z, the susceptibility and correlations <S_0 S_r> of the Ising ferromagnet;
  - ln Z of a single pair of unit vectors, which contains all moments of n_1·n_2.
"""
import json
from itertools import combinations_with_replacement
import glc
import glc.experimental as ex

# GLC takes three lattice directions. In d > 3, steps of 23 sites stand for the others.
# They could only be mistaken for real steps on a closed path of 24 bonds or more.
steps = [[1, 0, 0], [0, 1, 0], [0, 0, 1], [23, 0, 0], [0, 23, 0], [0, 0, 23]]
lattices = {
    "sq": steps[:2],
    "sc": steps[:3],
    "fcc": steps[:3] + [[1, -1, 0], [1, 0, -1], [0, 1, -1]],
    "shc4": steps[:4],
    "shc5": steps[:5],
    "shc6": steps[:6],
}
# ln Z through this power of K. The susceptibility goes two powers less far.
orders = {"sq": 14, "sc": 14, "fcc": 7, "shc4": 12, "shc5": 17, "shc6": 17}

cell = glc.unit_cell([1, 0, 0], [0, 1, 0], [0, 0, 1])
site = cell.add_site([0, 0, 0])

ising = {}
for lattice, bonds in lattices.items():
    model = glc.model(cell, spin=glc.classical_ising())
    for step in bonds:
        model.add_exchange(site, site, step, -1)
    calc = ex.renormalized_high_temperature(model, order=orders[lattice], arithmetic="rational")
    calc.add_observable("S", glc.spin("z"))
    result = calc.run()
    ising[lattice] = {
        "log Z": [str(c) for c in result.log_partition().coefficients],  # without ln 2
        "T chi": [str(c) for c in result.susceptibility("S").coefficients[1:]],
    }

# Correlations for Table V, whose last power compared is two higher than the order here.
for lattice, order in {"sq": 12, "sc": 12, "shc4": 10, "shc5": 8}.items():
    # Exact correlations need quantum spins. S = 2Sᶻ of a spin 1/2 is the same Ising spin.
    model = glc.model(cell, spin=0.5)
    for step in lattices[lattice]:
        model.add_exchange(site, site, step, [[0, 0, 0], [0, 0, 0], [0, 0, -4]])
    calc = glc.high_temperature(model, order=order, algorithm="abstract_graphs", arithmetic="rational")
    calc.add_static_structure_factor({"S": glc.spin([0, 0, 2])})
    correlations = calc.run(threads=8).connected_correlations("S", "S")

    # One displacement r = (r_1 ≤ r_2 ≤ ...) for each set related by symmetry. <S_0 S_r>
    # starts at the power Σ r_i and its square at twice that. Nearest neighbours follow from ln Z.
    ising[lattice]["correlations"] = []
    for r in combinations_with_replacement(range(order), len(lattices[lattice])):
        if 2 <= sum(r) <= order/2 + 1:
            place = tuple(sum(n*step[i] for n, step in zip(r, lattices[lattice])) for i in range(3))
            ising[lattice]["correlations"].append([r, [str(c) for c in correlations[place]]])

# ln of the average of exp(K n_1·n_2) over two unit vectors with m components.
pair = {}
for m in (1, 2, 3, 4):
    model = glc.model()
    n1, n2 = [model.add_spin(glc.classical_spin(m)) for _ in range(2)]
    model.add_exchange(n1, n2, [0], -1)
    result = glc.high_temperature(model, order=8, arithmetic="rational").run()
    pair[m] = [str(c) for c in result.log_partition(per="cell").coefficients]

with open("result.json", "w") as f:
    json.dump({"Ising": ising, "pair": pair}, f)
