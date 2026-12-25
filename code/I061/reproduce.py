"""Pardini and Singh, Phys. Rev. B 79, 094413 (2009), arXiv:0901.0894, Fig. 3.

Spin-1/2 Heisenberg antiferromagnet on the square lattice with an edge along x, Eq. (1),
    H = Σ_<ij> [Sᶻ_i Sᶻ_j + λ (Sˣ_i Sˣ_j + Sʸ_i Sʸ_j)],
with J1 = 1 on the bonds perpendicular to the edge and J' = 1 on those along it. Expanded in λ
about the Néel state. Twice the staggered moment, 2<Sᶻ>, in the rows R = 2 to 5 and in the bulk,
through λ¹⁰. The edge is the row R = 0.
"""
import json
import glc

data = {}

# A strip of 16 rows, periodic along x with two sites per row. At order 10 a cluster has at most
# ten sites, so one that starts from row 5 does not reach the far edge.
cell = glc.unit_cell([2, 0], [0, 17], dimension=1)
positions = [(x, y) for y in range(16) for x in range(2)]
for r in positions:
    cell.add_site(r)
sign = [(-1)**(x + y) for x, y in positions]
model = glc.model(cell, spin=0.5)
model.add_exchange(glc.neighbours(cell), 1)
for R in (2, 3, 4, 5):
    # 748,830 clusters, above the default limit of 100,000.
    calc = glc.ising(model, axes=[[0, 0, s] for s in sign], order=10, algorithm="sites",
                     symmetry=True, limits={"max_clusters": 1_000_000})
    # The staggered sum over the two sites of the row is twice the moment.
    weights = [s if y == R else 0 for s, (x, y) in zip(sign, positions)]
    calc.add_observable("moment", glc.spin("z", weights=weights))
    data[R] = calc.run(threads=8).expectation("moment", per="cell").coefficients

# The bulk. Rotating the spins of one sublattice by π about y turns the Néel state into a
# ferromagnet with one site per cell. Sˣ and Sᶻ change sign there.
cell = glc.unit_cell([1, 0], [0, 1])
cell.add_site([0, 0])
model = glc.model(cell, spin=0.5)
model.add_exchange(glc.neighbours(cell), [[-1, 0, 0], [0, 1, 0], [0, 0, -1]])
calc = glc.ising(model, axes=[[0, 0, 1]], order=10, algorithm="sites", symmetry=True)
calc.add_observable("moment", glc.spin("z", weights=[2]))
data["bulk"] = calc.run().expectation("moment", per="cell").coefficients

with open("result.json", "w") as f:
    json.dump(data, f)
