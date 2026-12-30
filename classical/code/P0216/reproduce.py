"""Campostrini, Pelissetto, Rossi and Vicari, Phys. Rev. E 57, 184 (1998), Table VII and
Appendix C, Eqs. (C3), (C4) and (C6)-(C9). In arXiv:cond-mat/9705086 they are Table XI and
Appendix E, Eqs. (E1), (E2) and (E4)-(E7).

O(N) models on the simple cubic and diamond lattices, Eq. (5),
    S = -Nβ Σ_<xy> s_x·s_y,
where s_x is a unit vector with N components (N = 1 is the Ising model).
High-temperature series for the correlations <s¹_0 s¹_x> of one spin component.
"""
import json
import glc
import glc.experimental as ex

data = {"diamond": {}, "cubic": {}}

# Diamond lattice, in units where neighbours are √3 apart. Series in β.
cell = glc.unit_cell([0, 2, 2], [2, 0, 2], [2, 2, 0])
cell.add_site([0, 0, 0])
cell.add_site([1, 1, 1])
# N, its spin component, and the highest power of β for the correlations and for their sum.
# The paper goes to β²¹.
for N, axis, pair_order, sum_order in [(1, "z", 10, 12), (2, "x", 10, 13), (3, "x", 8, 13)]:
    model = glc.model(cell, spin=glc.classical_spin(N))
    model.add_exchange(glc.neighbours(cell), -N)

    # Σ_x <s¹_0 s¹_x>, exactly. The order counts two powers of β that belong to the field.
    calc = ex.renormalized_high_temperature(model, order=sum_order+2, arithmetic="rational")
    calc.add_observable("s", glc.spin(axis))
    total = calc.run(threads=8).susceptibility("s").coefficients[1:]

    # Correlations of a site of the first kind (a) with the sites of both kinds (a and b). There are over
    # 100,000 clusters. max_clusters adds a count limit to the workspace budget.
    calc = glc.high_temperature(model, order=pair_order, symmetry=True,
                                limits={"max_clusters": 4_000_000})
    calc.add_static_structure_factor({"a": glc.spin(axis, weights=[1, 0]),
                                      "b": glc.spin(axis, weights=[0, 1])})
    result = calc.run(threads=8)
    pairs = []
    for kind, shift in [("a", 0), ("b", 1)]:
        for (i, j, k), series in result.connected_correlations("a", kind).items():
            x = [2*(j+k) + shift, 2*(i+k) + shift, 2*(i+j) + shift]
            pairs.append([x, [c.real for c in series]])
    data["diamond"][N] = {"sum": [str(c) for c in total], "pairs": pairs}

# Simple cubic lattice, as series in Nβ. The paper goes to β¹⁵.
cell = glc.unit_cell([1, 0, 0], [0, 1, 0], [0, 0, 1])
cell.add_site([0, 0, 0])
for N, axis, order in [(2, "x", 9), (3, "x", 8), (4, [1, 0, 0, 0], 7)]:
    model = glc.model(cell, spin=glc.classical_spin(N))
    model.add_exchange(glc.neighbours(cell), -1)
    calc = glc.high_temperature(model, order=order, symmetry=True,
                                limits={"max_clusters": 4_000_000})
    calc.add_static_structure_factor({"s": glc.spin(axis)})
    pairs = calc.run(threads=8).connected_correlations("s", "s")
    data["cubic"][N] = [[x, [c.real for c in series]] for x, series in pairs.items()]

# The Ising model (N = 1) as spins 1/2 with s = 2Sᶻ, which reaches β¹⁰. GLC expands in 1/T for
# H = -Σ_<xy> Sᶻ_x Sᶻ_y, so that β = 1/4T and <s_0 s_x> = 4 <Sᶻ_0 Sᶻ_x>.
model = glc.model(cell, spin=1/2)
model.add_exchange(glc.neighbours(cell), [[0, 0, 0], [0, 0, 0], [0, 0, -1]])
calc = glc.high_temperature(model, order=10, algorithm="abstract_graphs", arithmetic="rational",
                            limits={"max_clusters": 4_000_000})
calc.add_static_structure_factor({"Sz": glc.spin("z")})
pairs = calc.run(threads=8).connected_correlations("Sz", "Sz")
data["cubic"][1] = [[x, [float(4**(n+1) * c) for n, c in enumerate(series)]]
                    for x, series in pairs.items()]

with open("result.json", "w") as f:
    json.dump(data, f)
