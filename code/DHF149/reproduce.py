"""Shevchenko, Kotov and Sushkov, Phys. Rev. B 60, 3305 (1999). Dimerized frustrated chain, Eq. (1),

    H = J Σ_i {[1 + δ (-1)^i] S_i·S_{i+1} + α S_i·S_{i+2}},  spin 1/2.
Here the strong bond J⊥ = J(1+δ) is 1, the weak bond J(1-δ) is w and the second-neighbour
exchange Jα is y. Expansion to second order in w and y about isolated dimers, for the energy of a
triplet and for the spectral weight of a triplet and of a bound pair of triplets.
"""
import json
import glc

cell = glc.unit_cell([1])  # one dimer
a, b = cell.add_site([0]), cell.add_site([0.5])

def expansion(w, y):
    model = glc.model(cell, spin=0.5)
    model.add_exchange(a, b, [0], 1)
    model.add_exchange(b, a, [1], w)
    model.add_exchange(a, a, [1], y)
    model.add_exchange(b, b, [1], y)
    # The strong bond is the unperturbed part. w and y are scaled together.
    return glc.local_product(model, blocks=[[a, b]], order=2)

# Energy. Four ratios of w and y test every term of Eq. (17).
dispersion = []
for w, y in [(1, 0), (0, 1), (1, 1/2), (1, 1/4)]:
    calc = expansion(w, y)
    calc.add_excitations()
    hopping = calc.run().hopping
    # The three triplet states are equivalent. Keep the hopping by d dimers of the first.
    amplitudes = [hopping.get((0, 0, (d, 0, 0)), [0, 0, 0]) for d in range(3)]
    dispersion.append({"w": w, "y": y, "hopping": [[c.real for c in t] for t in amplitudes]})

# Weights in the dynamical structure factor of Sᶻ for y = w/2, the disordered line λ = 0.
# The paper has neighbouring spins at distance 1, so a dimer has length 2. Its momentum
# q = πj/8 is j/8 in units of the reciprocal lattice vector.
momenta = [[j/8] for j in range(1, 9)]
calc = expansion(w=1, y=1/2)
calc.add_two_particle(momenta=momenta)
calc.add_dynamical_structure_factor({"Sz": glc.spin("z")})
result = calc.run()
weights = []
# A spin operator only reaches pairs with total spin 1, which change sign when the two triplets
# are exchanged.
for q, point in zip(momenta, result.pair_bound_series(momenta, flavor_exchange="antisymmetric")):
    bound, = point.bound_states
    weights.append({"q/pi": q[0],
                    "triplet": result.one_particle_weight("Sz", momentum=q).coefficients,
                    "bound pair": bound.weight("Sz").coefficients})

with open("result.json", "w") as f:
    json.dump({"dispersion": dispersion, "weights": weights}, f)
