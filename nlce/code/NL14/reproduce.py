"""Pardini, Menon, Hau-Riege and Singh, Phys. Rev. B 100, 144437 (2019).

Transverse-field Ising antiferromagnet on the pyrochlore lattice, Eq. (1) without disorder,
    H = Σ_<ij> σᶻ_i σᶻ_j - h Σ_i σˣ_i,
with Pauli matrices σ = 2S and J = 1. Ground states of the eight clusters with up to five
tetrahedra. compare.py combines them in the linked cluster sums of Eqs. (6) and (7).
"""
import csv
import json
from itertools import combinations
import numpy as np
import glc

# Two tetrahedra share at most one spin, and up to five of them form no closed loop. A cluster
# is then given by the pairs of tetrahedra that share a spin. The second entry lists one
# tetrahedron of each kind and how many there are.
clusters = {"1": ([], {}),
            "2": ([(0, 1)], {0: 2}),
            "3": ([(0, 1), (1, 2)], {0: 2, 1: 1}),
            "4 chain": ([(0, 1), (1, 2), (2, 3)], {0: 2, 1: 2}),
            "4 star": ([(0, 1), (0, 2), (0, 3)], {0: 1, 1: 3}),
            "5 chain": ([(0, 1), (1, 2), (2, 3), (3, 4)], {0: 2, 1: 2, 2: 1}),
            "5 fork": ([(0, 1), (0, 2), (0, 3), (3, 4)], {0: 1, 1: 2, 3: 1, 4: 1}),
            "5 star": ([(0, 1), (0, 2), (0, 3), (0, 4)], {0: 1, 1: 4})}

def ground_state(shared, h, solver, inside=None):
    """The ground state of one cluster, solved as an isolated cell.

    The spins that belong to one tetrahedron only are equivalent. The ground state for h > 0 is
    unique and symmetric in them, so r of these spins 1/2 act as one spin r/2.
    With "inside", the spins of that tetrahedron are placed at x < 1/2 and all others at x > 1/2.
    """
    tetrahedra = max((t for pair in shared for t in pair), default=0) + 1
    groups = [(1, pair) for pair in shared]
    for t in range(tetrahedra):
        r = 4 - sum(t in pair for pair in shared)
        if r:
            groups.append((r, (t,)))

    model = glc.model(glc.unit_cell([1]), field=[2*h, 0, 0])
    spins = []
    for n, (r, members) in enumerate(groups):
        x = (n + 1)/(2*len(groups) + 2)
        if inside is not None and inside not in members:
            x += 1/2
        # The bonds within a group give Σ_i<j σᶻ_i σᶻ_j = 2 m² - r/2 with m the total Sᶻ.
        m = np.arange(r + 1) - r/2
        onsite = np.diag(2*m**2 - r/2).tolist() if r > 1 else None
        spins.append(model.add_spin(r/2, [x], onsite=onsite))
    for (a, (_, s)), (b, (_, t)) in combinations(list(zip(spins, groups)), 2):
        if set(s) & set(t):  # both groups belong to the same tetrahedron
            model.add_exchange(a, b, [0], [[0, 0, 0], [0, 0, 0], [0, 0, 4]])
    return glc.nlce(model, expansion=glc.cells(), order=1, ground_state=True, **solver)

# The fields h/J read from the figure.
with open("reference.csv") as f:
    fields = sorted({float(row["x"]) for row in csv.DictReader(f)})

data = {"h": fields}
for name, (shared, kinds) in clusters.items():
    data[name] = {"mx": [], "entropy": []}
    for h in fields:
        # The larger clusters need more than the default 500 iterations. For the star of five
        # at high field the iteration fails, and the full matrix is diagonalized.
        solver = {"limits": {"nlce_max_iterations": 4000}}
        if name == "5 star" and h > 4:
            solver = {"solver": "ed"}
        calc = ground_state(shared, h, solver)
        calc.add_expectation("mx", glc.spin([2, 0, 0]))
        total = calc.run().expectation("mx", per="cell").at_order(1)[0]
        data[name]["mx"].append(total)  # Σ_i <σˣ_i>
        # Entanglement entropy of each tetrahedron with the rest of its cluster, added up. One
        # tetrahedron alone has none.
        entropy = 0
        for t, count in kinds.items():
            cut = glc.renyi_entropy(ground_state(shared, h, solver, inside=t), planes=[([1], 1/2)],
                                    indices=[1])
            entropy += count*cut.entropy(index=1).at_order(1)[0]
        data[name]["entropy"].append(entropy)

with open("result.json", "w") as f:
    json.dump(data, f)
