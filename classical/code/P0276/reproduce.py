"""Rajan and Riseborough, Phys. Rev. B 27, 532 (1983), Tables I-IV.

Ising magnet on a d-dimensional hypercubic lattice with random bonds, Eq. (2),
    H = -Σ_<ij> J_ij S_i S_j - H Σ_i S_i,  S = ±1.
The J_ij are independent with any distribution P(J). The series are in the moments
<tanhⁿβJ> of that distribution and in tanh βH.

GLC gives log Z and spin correlations at H = 0 on small open boxes with bonds J or -J,
for every choice of signs that matters, in powers of K = βJ. The signs show which bonds each term
uses. compare.py collects these terms, averages them over P(J) and sums over the boxes.
"""
import json
from itertools import combinations, product
import glc

# Boxes for log Z through tanh¹⁰ in two dimensions and through tanh⁷ in more.
# Correlations are needed for the first six only, through tanh⁸.
boxes = ["2", "22", "23", "24", "33", "222", "25", "34"]

data = {}
for name in boxes:
    points = list(product(*[range(int(side)) for side in name]))
    sites = range(len(points))
    bonds = [(i, j) for i, j in combinations(sites, 2)
             if sum(abs(a - b) for a, b in zip(points[i], points[j])) == 1]
    # Reversing S_i reverses the signs of the bonds at i. This makes one bond to each
    # site from an earlier one positive. Only the signs of the other bonds matter.
    fixed = [next(b for b in bonds if b[1] == j) for j in sites[1:]]
    free = [b for b in bonds if b not in fixed]

    runs = []
    for signs in product([1, -1], repeat=len(free)):
        sign = dict.fromkeys(fixed, 1) | dict(zip(free, signs))
        model = glc.model()
        spins = [model.add_spin(glc.classical_ising()) for _ in sites]
        links = {(i, j): model.add_exchange(spins[i], spins[j], [0], -sign[i, j]) for i, j in bonds}

        calc = glc.high_temperature(model, order=7 if name == "222" else 10)
        run = {"signs": signs, "log Z": calc.run(threads=8).log_partition(per="cell").coefficients}

        if name not in ("25", "34"):
            calc = glc.high_temperature(model, order=7 if name == "222" else 8)
            calc.add_static_structure_factor(
                {f"S{i}": glc.spin("z", weights=[int(i == j) for j in sites]) for i in sites})
            result = calc.run(threads=8)
            run["pairs"] = [[c.real for c in result.connected_correlation(f"S{i}", f"S{j}", [0])]
                            for i, j in combinations(sites, 2)]
        if name == "22":  # <S₀S₁S₂S₃>, with bonds 01 and 23 on opposite sides of the square
            calc = glc.high_temperature(model, order=8)
            calc.add_static_structure_factor({"S0 S1": glc.bond_operator(links[0, 1].bond, 1),
                                              "S2 S3": glc.bond_operator(links[2, 3].bond, 1)})
            run["four"] = [c.real for c in calc.run().correlation("S0 S1", "S2 S3", [0])]
        runs.append(run)
    data[name] = {"fixed": fixed, "free": free, "runs": runs}

with open("result.json", "w") as f:
    json.dump(data, f)
