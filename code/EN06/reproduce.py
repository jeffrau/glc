"""Kallin, Stoudenmire, Fendley, Singh and Melko, J. Stat. Mech. (2014) P06009, Figs. 5 and 6.

Spin-1/2 Heisenberg model on two stacked square lattices, Eq. (3), at its quantum critical point,
    H = J Σ_<ij> (S_1i·S_1j + S_2i·S_2j) + J⊥ Σ_i S_1i·S_2i,  J⊥/J = 2.522.
The ground states of rectangles of nx × ny sites in each layer are combined by inclusion and
exclusion, Eqs. (5) and (6). Energy per site, and the Rényi entropy S_α = ln Tr(ρ_A^α)/(1 - α),
or -Tr ρ_A ln ρ_A at α = 1, of one right-angle corner in the boundary of A, Eq. (18), with the
straight parts subtracted.
"""
import json
import glc

cell = glc.unit_cell([1, 0], [0, 1])
layers = [cell.add_site([0, 0]) for _ in range(2)]
model = glc.model(cell, spin=0.5)
model.add_exchange(*layers, [0, 0], 2.522)
for layer in layers:
    for step in ([1, 0], [0, 1]):
        model.add_exchange(layer, layer, step, 1)

# The paper sums the rectangles in two ways.
#   average  by O_1 = (nx + ny)/2, which is 1 + n/2 at GLC's order n
#   area     by O_2 = nx·ny, which is GLC's order n
# It goes to O_1 = 4.5 and O_2 = 20. Here the sums end at O_1 = 3 and O_2 = 9.
corner = [([1, 0], 0.5), ([0, 1], 0.5)]  # two perpendicular planes between the sites
indices = [1, 1.125, 1.25, 1.5, 2]
data = {}
for name, ordering, order in [("average", "arithmetic", 4), ("area", "area", 9)]:
    calc = glc.nlce(model, order=order, ground_state=True, expansion=glc.rectangles(ordering=ordering))
    energy = calc.run(threads=8).energy
    entropy = glc.renyi_entropy(calc, planes=corner, indices=indices, threads=8)
    data[name] = {"energy": {n: energy.at_order(n)[0] for n in range(2, order + 1)}}
    for a in indices:
        data[name][f"V{a}"] = {n: entropy.entropy(a).at_order(n)[0] for n in range(2, order + 1)}

with open("result.json", "w") as f:
    json.dump(data, f)
