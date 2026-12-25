"""Collins, Hamer and Zheng, Phys. Rev. B 74, 144414 (2006). Alternating spin-1/2 chain, Eq. (4),

    H = Σ_{i odd} S_i·S_{i+1} + λ Σ_{i even} S_i·S_{i+1}.
Expansion in λ about isolated dimers: ground-state energy, energy and spectral weight of one
triplet, and the bound states of two triplets with their weight.
"""
import json
import glc

# One dimer per cell. Momenta K are quoted for unit spacing between dimers, and the two spins
# of a dimer are a = 1/2 apart, as in the paper's uniform lattice.
cell = glc.unit_cell([1])
left, right = cell.add_site([0]), cell.add_site([0.5])
model = glc.model(cell, spin=0.5)
model.add_exchange(left, right, [0], 1)
model.add_exchange(right, left, [1], 1)  # multiplied by λ

# The energy is printed through λ³ and everything else through λ² or less.
calc = glc.local_product(model, blocks=[[left, right]], order=3)
# With a = 1/2 the weights are even in K with period 4π, so 0 < K <= 2π covers them. They
# vanish at K = 0.
momenta = [[j/16] for j in range(1, 17)]  # K/2π
calc.add_two_particle(momenta=momenta)
calc.add_dynamical_structure_factor({"Sz": glc.spin("z")})
result = calc.run()

# Hopping amplitude of one triplet by n dimers.
hopping = [[c.real for c in result.hopping[0, 0, (n, 0, 0)]] for n in range(4)]
# Intensity of the triplet in S^zz(K), per spin.
weight = [result.one_particle_weight("Sz", momentum=K).coefficients for K in momenta]

# Bound states of two triplets. The triplet one exists for 1/3 < K/2π < 2/3.
pairs = {}
for point in result.pair_bound_series([[0.45], [0.475], [0.5]]):
    pairs[point["q"][0]] = {
        # Range of the first-order energies of two free triplets.
        "continuum": point["shells"][0]["continuum"],
        "bound": [{"multiplicity": pole.multiplicity, "energy": pole.energy.coefficients,
                   "weight": pole.weight("Sz").coefficients} for pole in point.bound_states]}

with open("result.json", "w") as f:
    json.dump({"energy": result.energy.coefficients, "hopping": hopping,
               "momenta": momenta, "weight": weight, "pairs": pairs}, f)
