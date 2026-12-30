"""Reeve, Betts and Rogiers, J. Phys. C 10, 1941 (1977). Spin-1/2 XY ferromagnet on the square and
triangular lattices with quenched vacancies.

    H = -J Σ_<ij> (a†_i a_j + a_i a†_j) = -2J Σ_<ij> (Sˣ_i Sˣ_j + Sʸ_i Sʸ_j)
between neighbours that both carry a spin. A site carries a spin with probability p. K = J/k_B T.
1. Series in K at p = 1 for ln Z per site, and on the triangular lattice for the fluctuation
   Y = <(Σ_i 2Sˣ_i)²>/N, for Eqs. (2.1) to (2.3).
2. Series in p at K = 0.65 for Y on the triangular lattice, for Eq. (2.4). The coefficient of pⁿ
   is the contribution of the connected clusters of n sites.
"""
import json
from math import sqrt
import glc

XY = [[-2, 0, 0], [0, -2, 0], [0, 0, 0]]

square = glc.unit_cell([1, 0], [0, 1])
square.add_site([0, 0])
model = glc.model(square, spin=0.5)
model.add_exchange(glc.neighbours(square), XY)
result = glc.high_temperature(model, order=6).run()
data = {"square": {"lnZ": result.log_partition().coefficients}}

triangular = glc.unit_cell([1, 0], [1/2, sqrt(3)/2])
triangular.add_site([0, 0])
model = glc.model(triangular, spin=0.5)
model.add_exchange(glc.neighbours(triangular), XY)
# There are over 100,000 clusters. max_clusters adds a count limit to the workspace budget.
calc = glc.high_temperature(model, order=7, limits={"max_clusters": 1_000_000})
calc.add_static_structure_factor({"2Sx": glc.spin([2, 0, 0])})
result = calc.run(threads=8)
data["triangular"] = {"lnZ": result.log_partition().coefficients,
                      "Y": result.variance("2Sx").coefficients}

calc = glc.nlce(model, order=7, betas=[0.65], symmetry=True)
calc.add_static_structure_factor({"2Sx": glc.spin([2, 0, 0])}, momenta=[[0, 0]])
Y = calc.run(threads=8).variance("2Sx", momentum=[0, 0])
data["triangular"]["Y at K=0.65"] = [y for y, in Y.increments]  # 1, 2, ..., 7 sites

with open("result.json", "w") as f:
    json.dump(data, f)
