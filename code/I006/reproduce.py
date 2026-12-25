"""Zheng and Oitmaa, Phys. Rev. B 63, 064425 (2001), Tables II, III and V.

Spin-1/2 antiferromagnet on the chain, square and simple cubic lattices,
    H = Σ_<ij> [Sᶻ_i Sᶻ_j + λ (Sˣ_i Sˣ_j + Sʸ_i Sʸ_j)],
expanded in λ about the Néel state. Correlations <Sᶻ_0 Sᶻ_r> and <Sʸ_0 Sʸ_r>.
The paper multiplies H by 2J, which changes no correlation. Its tables are for
zero staggered field, t = 0.

Rotating every spin of one sublattice by π about y turns the Néel state into a
ferromagnet with one site per cell: Sˣ and Sᶻ change sign there and Sʸ does not.
The results saved here are for the rotated spins.
"""
import json
import glc

def antiferromagnet(dim):
    cell = glc.unit_cell(*[[int(i == j) for j in range(dim)] for i in range(dim)])
    cell.add_site([0]*dim)
    model = glc.model(cell, spin=0.5)
    model.add_exchange(glc.neighbours(cell), [[-1, 0, 0], [0, 1, 0], [0, 0, -1]])
    return model

def expansion(model, order):
    # Up to several million clusters, above the default limit of 100,000.
    return glc.ising(model, axes=[[0, 0, 1]], order=order, algorithm="sites",
                     symmetry=True, limits={"max_clusters": 25_000_000})

data = {}

# Separation r = 4 on the chain, through λ²² for Sᶻ and λ²⁰ for Sʸ.
data["chain"] = {}
for name, order in [("z", 22), ("y", 20)]:
    calc = expansion(antiferromagnet(1), order)
    calc.add_static_structure_factor({"S": glc.spin(name)}, pairs=[{"a": 0, "b": 0, "delta": [4]}])
    result = calc.run(threads=8)
    data["chain"][name] = [c.real for c in result.correlation("S", "S", [4])]

# Square and simple cubic lattices. Nearest neighbours follow from the energy per site.
# The other separations are along the diagonal and along an axis.
for lattice, dim, order in [("square", 2, 14), ("sc", 3, 12)]:
    model = antiferromagnet(dim)
    data[lattice] = {"energy": expansion(model, order).run(threads=8).energy.coefficients}
    for name in ["z", "y"]:
        calc = expansion(model, 8)
        calc.add_static_structure_factor({"S": glc.spin(name)})
        result = calc.run(threads=8)
        data[lattice][name] = {
            f"{x}{y}": [c.real for c in result.correlation("S", "S", [x, y, 0][:dim])]
            for x, y in [(1, 1), (2, 0), (3, 0), (4, 0)]}

with open("result.json", "w") as f:
    json.dump(data, f)
