"""Sherman, Devakul, Hastings and Singh, Phys. Rev. E 93, 022128 (2016), Fig. 8 at T = 0.

Transverse-field Ising model on the square lattice,
    H = -J Σ_<ij> Sᶻ_i Sᶻ_j - Σ_i Sˣ_i.
Entanglement negativity per bond cut by a straight line, from a numerical linked cluster
expansion in connected sets of up to eight sites. The paper surrounds each cluster with
fixed up spins, which selects the ordered state. With n = 1/2 - Sᶻ, up to a constant,
    H = -J Σ_<ij> n_i n_j - Σ_i (Sˣ_i + 2J Sᶻ_i),
and a cluster of this model has the fixed spins built in, because n = 0 on an up spin.
"""
import json
import glc

data = {}
for i in range(10, 251, 3):  # J from 0.10 to 2.50, the points read from the figure
    J = i/100
    cell = glc.unit_cell([1, 0], [0, 1])
    model = glc.model(cell)
    up_down = [[-J, -1/2], [-1/2, J]]  # -Sˣ - 2J Sᶻ
    model.add_local(up_down, {"n": [[0, 0], [0, 1]]})
    model.add_product(glc.neighbours(cell), "n", "n", coefficient=-J)
    calc = glc.nlce(model, expansion=glc.sites(), order=8, ground_state=True, solver="ed")
    # In a pure state the negativity is the Rényi entropy of index 1/2.
    # The plane x = 1/2 cuts the bonds between two columns of sites.
    result = glc.renyi_entropy(calc, planes=[([1, 0], 0.5)], indices=[0.5], threads=8)
    negativity = result.entropy(0.5)
    data[J] = {order: negativity.at_order(order)[0] for order in (7, 8)}

with open("result.json", "w") as f:
    json.dump(data, f)
