"""Khatami, Phys. Rev. B 94, 125114 (2016), Fig. 6(d).

Spin-1/2 Heisenberg antiferromagnet on the simple cubic lattice, the limit of the half-filled
Hubbard model at large U,
    H = J Σ_<ij> S_i·S_j,  J = 1.
Numerical linked cluster expansion for the staggered structure factor, Eq. (6),
    S_AF = (1/L) Σ_jk exp[iq·(r_j - r_k)] <Sᶻ_j Sᶻ_k>,  q = (π, π, π),
which includes the terms j = k. Order n contains every connected cluster of up to n sites.
"""
import json
import glc

# The figure labels only the first and last curve. The caption says the grid is uniform.
T = [0.90, 0.95, 1.00, 1.05, 1.10]

cell = glc.unit_cell([1, 0, 0], [0, 1, 0], [0, 0, 1])
a = cell.add_site([0, 0, 0])
model = glc.model(cell, spin=0.5)
for direction in ([1, 0, 0], [0, 1, 0], [0, 0, 1]):
    model.add_exchange(a, a, direction, 1)

# The paper goes to 14 sites. Eight sites already give 162,913 clusters. We allow 12 GiB for the support
# workspace.
calc = glc.nlce(model, expansion=glc.sites(), order=8, temperatures=T, symmetry=True,
                limits={"max_clusters": 2_000_000, "max_support_workspace_bytes": 12*2**30})
calc.add_static_structure_factor({"z": glc.spin("z")})
# <Sᶻ_j Sᶻ_k> minus <Sᶻ_j><Sᶻ_k>, which is zero. Momenta are in units of 2π.
S = calc.run(threads=8).variance("z", momentum=[1/2, 1/2, 1/2])

# Summed through clusters of 1 to 8 sites.
with open("result.json", "w") as f:
    json.dump({"T": T, "S_AF": [S.at_order(n) for n in range(1, 9)]}, f)
