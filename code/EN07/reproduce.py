"""Stoudenmire, Gustainis, Johal, Wessel and Melko, Phys. Rev. B 90, 235106 (2014), Figs. 4 and 6.

Entropy of a right-angle corner in the ground state of two models on the square lattice.
  H1  Eq. (5), XY model with Pauli matrices on two stacked layers n = 1, 2,
      H = Σ_n Σ_<ij> (σˣ_in σˣ_jn + σʸ_in σʸ_jn) + J⊥ Σ_i (σˣ_i1 σˣ_i2 + σʸ_i1 σʸ_i2),
      at its critical point J⊥ = 5.460
  H2  Eq. (6), spin one, H = Σ_<ij> S_i·S_j + D Σ_i (Sᶻ_i)², at its critical point D = 5.625
  D7  the same as H2 at D = 7, away from the critical point
The ground states of rectangles of Nx × Ny sites in each layer are combined by inclusion and
exclusion. Each rectangle contributes the Rényi entropies S_α = ln Tr(ρ_A^α)/(1 - α), or
-Tr ρ_A ln ρ_A at α = 1, of all cuts with one corner, with the straight parts subtracted.
"""
import json
import glc

steps = [[1, 0], [0, 1]]

# H1 with σ = 2S, divided by four. The scale of H does not change the ground state.
bilayer = glc.model(glc.unit_cell(*steps))
layers = [bilayer.add_spin(0.5, [0, 0]) for _ in range(2)]
bilayer.add_exchange(*layers, [0, 0], [[5.46, 0, 0], [0, 5.46, 0], [0, 0, 0]])
for layer in layers:
    for step in steps:
        bilayer.add_exchange(layer, layer, step, [[1, 0, 0], [0, 1, 0], [0, 0, 0]])

def spin_one(D):
    model = glc.model(glc.unit_cell(*steps))
    # D(Sᶻ)² as a matrix between the states Sᶻ = 1, 0, -1.
    s = model.add_spin(1, [0, 0], onsite=[[D, 0, 0], [0, 0, 0], [0, 0, D]])
    for step in steps:
        model.add_exchange(s, s, step, 1)
    return model

# The paper sums all rectangles up to a mean side ℓ = (Nx + Ny)/2. That is GLC's order 2ℓ - 2.
# It goes to ℓ = 5 for H1 and 5.5 for spin one. Here ℓ ends at 3.
corner = [([1, 0], 0.5), ([0, 1], 0.5)]  # two perpendicular planes between the sites
data = {}
for name, model, indices, limits in [
        # In real arithmetic the iterative solver does not converge for the bilayer at ℓ = 3.
        # Complex arithmetic with more iterations does.
        ("H1", bilayer, [1, 1.5, 2, 3], {"thermal_real_arithmetic": False, "nlce_max_iterations": 1500}),
        ("H2", spin_one(5.625), [1, 1.5, 2, 3], None),
        ("D7", spin_one(7.0), [1, 1.5], None)]:
    calc = glc.nlce(model, ground_state=True, order=4, limits=limits,
                    expansion=glc.rectangles(ordering="arithmetic"))
    entropy = glc.renyi_entropy(calc, planes=corner, indices=indices, threads=8)
    data[name] = {a: {n: entropy.entropy(a).at_order(n)[0] for n in (2, 3, 4)} for a in indices}

with open("result.json", "w") as f:
    json.dump(data, f)
