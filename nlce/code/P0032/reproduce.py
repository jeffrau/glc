"""Sherman, Imai and Singh, Phys. Rev. B 94, 140415(R) (2016), Fig. 1.

Spin-1/2 Heisenberg antiferromagnet on the kagome lattice, Eq. (1),
    H = J Σ_<ij> S_i·S_j,  J = 1.
There is an oxygen nucleus at every bond ij, which feels O = Sᶻ_i + Sᶻ_j, Eq. (3). The second
frequency moment of its spectral function, Eq. (7), is an equal-time correlation,
    μ₂ = <[O, [H, O]]> = -J Σ_kl <Sˣ_k Sˣ_l + Sʸ_k Sʸ_l> = -(2/3) J Σ_kl <S_k·S_l>,
summed over the bonds kl that share exactly one end with ij.

Numerical linked cluster expansion in up to eight triangles. In a cluster with d_k bonds at
site k, bond kl counts for w = d_k + d_l - 2 oxygens, so the sum over oxygens is
    -(2/3) J Σ_kl w <S_k·S_l> = -(2/3) [4E + 3J Σ_kl (w - 4) <Sᶻ_k Sᶻ_l>].
Most bonds have w = 4. This script finds E and the last sum for each cluster.
"""
import csv
import json
from collections import Counter
import glc

# The different graphs that three to eight triangles of the kagome lattice can form. Those of one
# and two triangles cancel out of the sums through six, seven and eight.
with open("graphs.json") as f:
    graphs = json.load(f)

# Evaluate at the temperatures T/J read from the figure.
with open("reference.csv") as f:
    T = sorted({float(row["x"]) for row in csv.DictReader(f)})

data = {"T": T}
for name, graph in graphs.items():
    # One isolated cell. The positions of the sites do not matter.
    n = graph["sites"]
    cell = glc.unit_cell([1])
    sites = [cell.add_site([i/n]) for i in range(n)]
    model = glc.model(cell, spin=0.5)
    d = Counter(site for bond in graph["bonds"] for site in bond)
    bonds, tensors = [], []
    for k, l in graph["bonds"]:
        bond = model.add_exchange(sites[k], sites[l], [0], 1).bond
        w = d[k] + d[l] - 2
        if w != 4:
            bonds.append(bond)
            tensors.append([[0, 0, 0], [0, 0, 0], [0, 0, w - 4]])

    # To save memory on 17 spins, take one symmetry sector and eight states at a time.
    calc = glc.nlce(model, expansion=glc.cells(), order=1, temperatures=T, arithmetic="double",
                    limits={"nlce_sector_streaming": True, "nlce_batch_columns": 8})
    calc.add_expectation("edge", glc.bond_operator(bonds, tensors=tensors))
    result = calc.run(threads=1)
    data[name] = {"energy": result.energy_per_cell.at_order(1),
                  "edge": result.expectation("edge", per="cell").at_order(1)}

with open("result.json", "w") as f:
    json.dump(data, f)
