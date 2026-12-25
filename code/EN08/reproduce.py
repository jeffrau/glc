"""Sherman, Devakul, Hastings and Singh, Phys. Rev. E 93, 022128 (2016), Figs. 4-8.

Logarithmic negativity ln ||ρ^Γ|| of the thermal state ρ = exp(-βH)/Z across a cut, Eq. (1).
Γ transposes the spins on one side and ||·|| is the sum of |eigenvalues|. Spin 1/2.
  Figs. 4 and 6    Heisenberg chain, H = Σ_i S_i·S_{i+1}
  Figs. 5 and 7    Ising chain in a critical field, H = -2 Σ_i Sᶻ_i Sᶻ_{i+1} - Σ_i Sˣ_i
  Fig. 8, T = 0    square lattice, H = -J Σ_<ij> Sᶻ_i Sᶻ_j - Σ_i Sˣ_i
Numerical linked cluster expansion in connected sets of sites. The value through order L is
the negativity per cut from clusters of up to L sites.
"""
import json
import glc

# Largest L, exchange matrix, transverse field, and the β read from the figures.
chains = {
    "Heisenberg": (12, [[1, 0, 0], [0, 1, 0], [0, 0, 1]], 0,
                   {3*j/10 for j in range(3, 34)} | {3, 4, 5, 6, 8, 10, 12, 14, 20}),
    "Ising": (10, [[0, 0, 0], [0, 0, 0], [0, 0, -2]], 1,
              {6*j/10 for j in range(2, 34)} | {2, 3, 4, 5, 6, 8, 10, 15, 20, 30, 40, 60}),
}
data = {}
for name, (order, J, h, betas) in chains.items():
    betas = sorted(betas)
    chain = glc.model(field=[h, 0, 0])
    spin = chain.add_spin(0.5)
    chain.add_exchange(spin, spin, [1], J)
    calc = glc.nlce(chain, expansion=glc.sites(), order=order, betas=betas,
                    solver="ed", arithmetic="double")
    # The plane x = 1/2 cuts the bond between two neighbouring sites.
    result = glc.log_negativity(calc, planes=[([1], 0.5)], threads=8)
    data[name] = {"betas": betas,
                  "negativity": {n: list(result.at_order(n)) for n in range(2, order+1)}}

# The paper surrounds each cluster on the square lattice with fixed up spins, which selects
# the ordered state. With n = 1/2 - Sᶻ, up to a constant,
#     H = -J Σ_<ij> n_i n_j - Σ_i (Sˣ_i + 2J Sᶻ_i),
# and a cluster of this model has the fixed spins built in, because n = 0 on an up spin.
data["Square Ising"] = {}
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
    entropy = result.entropy(0.5)
    data["Square Ising"][J] = {n: entropy.at_order(n)[0] for n in (7, 8)}

with open("result.json", "w") as f:
    json.dump(data, f)
