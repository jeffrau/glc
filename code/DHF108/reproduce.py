"""Ward et al., Phys. Rev. Lett. 118, 177202 (2017), arXiv:1609.00198. Two-leg spin-1/2 ladder,

    H = Jr Σ_i S_{1,i}·S_{2,i} + Jl Σ_i (S_{1,i}·S_{1,i+1} + S_{2,i}·S_{2,i+1}),
where i counts the rungs and 1, 2 the legs. Energies of one triplet and of the spin-1 bound state
of two triplets, through order 3 in γ = Jl/Jr about isolated rungs, in units of Jr.
"""
import json
import glc

cell = glc.unit_cell([1])
leg1, leg2 = cell.add_site([0]), cell.add_site([0])
model = glc.model(cell, spin=0.5)
model.add_exchange(leg1, leg2, [0], 1)
model.add_exchange(leg1, leg1, [1], 1)
model.add_exchange(leg2, leg2, [1], 1)

# The rungs are the unperturbed blocks. The leg exchange is multiplied by γ.
calc = glc.local_product(model, blocks=[[leg1, leg2]], order=3)
calc.add_two_particle()
result = calc.run()

# Momenta q/2π along the ladder. One triplet exists at every q.
data = {"one triplet": [], "bound state": []}
for i in range(8):
    branch, = result.branches([i/8])
    data["one triplet"].append([i/8, branch.energy.coefficients])

# The bound state exists near q = π, to lowest order for 2π/3 < q < 4π/3. Two triplets have total
# spin 1 if their state changes sign when the two spin states are exchanged.
near_pi = [0.38, 0.41, 0.44, 0.47, 0.5]
points = result.pair_bound_series([[q] for q in near_pi], flavor_exchange="antisymmetric")
for q, point in zip(near_pi, points):
    pole, = point.bound_states
    data["bound state"].append([q, pole.energy.coefficients])

with open("result.json", "w") as f:
    json.dump(data, f)
