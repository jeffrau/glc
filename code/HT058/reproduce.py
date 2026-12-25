"""Reeve, J. Phys. C 9, 2575 (1976). Spin-1/2 XY ferromagnet on the fcc lattice with annealed vacancies.

    H = -J Σ_<ij> (a†_i a_j + a_i a†_j),  Eq. (1.1) without a field,
summed over neighbours that both carry a spin. a† and a raise and lower a spin. A chemical
potential μ controls the number of spins, and z = exp(μ/k_B T) is their activity (fugacity in the
paper). The temperature is t = K_c/K, where K = J/k_B T and K_c = 0.221 is the paper's critical
value without vacancies. Calculate per lattice site the density of spins n and the fluctuation
    Y = <Σ_ij (a†_i a_j + a_i a†_j)> = <(Σ_i 2Sˣ_i)²>,  Eq. (3.6),
at ten small values of z. A cluster of l sites first contributes at zˡ, so clusters of up to
three sites give n and Y exactly through z³.
"""
import json
from math import cos, log, pi
import glc

z = [0.01*(1 - cos(pi*(k + 0.5)/10)) for k in range(10)]  # Chebyshev points between 0 and 0.02

# Matrices in the basis vacancy, spin up, spin down
raising = [[0, 0, 0], [0, 0, 1], [0, 0, 0]]
lowering = [[0, 0, 0], [0, 0, 0], [0, 1, 0]]
twice_Sx = [[0, 0, 0], [0, 0, 1], [0, 1, 0]]
occupied = [[0, 0, 0], [0, 1, 0], [0, 0, 1]]

data = {}
for t in [1.0, 0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3]:
    K = 0.221/t
    data[t] = {"z": z, "n": [], "Y": []}
    for activity in z:
        mu = log(activity)  # energies are in units of k_B T
        cell = glc.unit_cell([0, 1, 1], [1, 0, 1], [1, 1, 0])
        model = glc.model(cell)
        site = model.add_local([[0, 0, 0], [0, -mu, 0], [0, 0, -mu]],
                               {"a+": raising, "a": lowering, "2Sx": twice_Sx, "n": occupied},
                               [0, 0, 0])
        model.add_product(glc.neighbours(cell), "a+", "a", -K)
        model.add_product(glc.neighbours(cell), "a", "a+", -K)
        calc = glc.nlce(model, order=3, betas=[1])
        calc.add_expectation({"n": glc.operator(site, "n"), "2Sx": glc.operator(site, "2Sx")})
        calc.add_covariances()
        result = calc.run()
        data[t]["n"].append(result.expectation("n", per="cell").values[-1][0])
        data[t]["Y"].append(result.variance("2Sx", per="cell").values[-1][0])

with open("result.json", "w") as f:
    json.dump(data, f)
