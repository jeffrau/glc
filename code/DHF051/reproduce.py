"""Trebst, Monien, Hamer, Zheng and Singh, Phys. Rev. Lett. 85, 4373 (2000).

Alternating spin-1/2 chain, Eq. (13) with α = 0,
    H = J Σ_i [1 + (-1)ⁱ δ] S_i·S_{i+1}.
Bound states of two triplets. Their Hamiltonian is expanded in λ = (1 - δ)/(1 + δ) about
decoupled dimers. The unit of energy here is the strong bond, (1 + δ)J.
"""
import json
import glc

cell = glc.unit_cell([1])
a, b = cell.add_site([0]), cell.add_site([0.5])
model = glc.model(cell, spin=0.5)
model.add_exchange(glc.neighbours(cell), 1)

# Exchange inside a dimer is the unperturbed part. The rest is multiplied by λ.
# The longest clusters have 12 dimers. Their states are stored without the zeros, and the
# clusters solved at the same time may use up to 16 GiB.
calc = glc.local_product(model, blocks=[[a, b]], order=11, wave_storage="sparse",
                         limits={"max_local_workspace_bytes": 16 * 1024**3})
calc.add_two_particle()
result = calc.run(threads=8)

# The paper solves the two-triplet problem, Eq. (11), at each coupling, with ∆1 and ∆2 summed
# through order 6 for singlets and 11 for triplets. It takes total momentum K = π/2 per site.
# A cell has two sites, so this is π per cell, which is 1/2 in units of 2π.
data = {}
for order in (6, 11):
    data[order] = []
    for i in range(1, 22):  # λ = i/40, the points of the figure
        # Two triplets up to 80 cells apart. The weakest pairs extend over many cells.
        point, = result.pair_spectrum([[1/2]], at=i/40, order=order, cutoff=80, mesh=256)
        data[order].append({"lambda": i/40, "continuum": point["continuum"][0][0],
                            "bound": [[s.multiplicity, s.energy] for s in point.bound_states]})

with open("result.json", "w") as f:
    json.dump(data, f)
