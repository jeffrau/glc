"""Pan, Phys. Rev. B 79, 134414 (2009). Néel temperature of the spin-1 antiferromagnet on the sc
and bcc lattices, Figs. 1 and 2.

    H = J Σ_<ij> [Sᶻ_i Sᶻ_j + λ (Sˣ_i Sˣ_j + Sʸ_i Sʸ_j)] - D Σ_i (Sᶻ_i)²,  Eq. (1),
with λ = 0 (Ising) or 1 (Heisenberg). The figures come from the staggered susceptibility
    χ/β = Σ_n a_n(x) (βJ)ⁿ,  Eq. (27), through n = 7 at fixed x = βD.

At D = 0 this is an ordinary high-temperature series. The curves with λ = 0 are also calculated
for D > 0. There GLC gives the full χ at chosen values of J on clusters of up to eight spins,
and compare.py takes the powers of J from a fit. Seven bonds connect at most eight spins.
"""
import json
import numpy as np
from numpy.polynomial.chebyshev import chebpts1
import glc

data = {}

# D = 0. The cell has one site on each sublattice.
data["D = 0"] = {}
for name, vectors in [("sc", ([0, 1, 1], [1, 0, 1], [1, 1, 0])),
                      ("bcc", ([1, 0, 0], [0, 1, 0], [0, 0, 1]))]:
    cell = glc.unit_cell(*vectors, coordinates="fractional")
    cell.add_site([0, 0, 0])
    cell.add_site([0.5, 0.5, 0.5])
    for λ in (0, 1):
        model = glc.model(cell, spin=1)
        model.add_exchange(glc.neighbours(cell), [[λ, 0, 0], [0, λ, 0], [0, 0, 1]])
        # The order counts two powers of β that belong to the field. There are over 100,000 clusters.
        # max_clusters adds a count limit to the workspace budget.
        calc = glc.high_temperature(model, order=9, symmetry=True, limits={"max_clusters": 2_000_000})
        calc.add_observable("M", glc.spin("z", weights=[1, -1]))
        chi = calc.run(threads=8).susceptibility("M")
        data["D = 0"][f"{name},{λ}"] = chi.coefficients[1:]

# D > 0 and λ = 0. Turning the spins of one sublattice over changes the sign of J and makes the
# staggered field uniform, so one site per cell is enough. Set D = 1. Then x = β, and D/J is
# x times kT_N/J. The values of x below cover D/J from 3.5 to 10.
_, _, Sz = glc.spin_components()
betas = np.linspace(0.55, 2.55, 21).tolist()
data["Ising"] = {"x": betas, "J_max": 0.069}
for name, cell in [("sc", glc.unit_cell([1, 0, 0], [0, 1, 0], [0, 0, 1])),
                   ("bcc", glc.unit_cell([-1, 1, 1], [1, -1, 1], [1, 1, -1]))]:
    site = cell.add_site([0, 0, 0])
    samples = []
    for t in chebpts1(16):
        J = t*data["Ising"]["J_max"]
        model = glc.model(cell, spin=1)
        model.set_onsite(site, -Sz**2)
        model.add_exchange(glc.neighbours(cell), [[0, 0, 0], [0, 0, 0], [0, 0, -J]])
        calc = glc.nlce(model, order=8, betas=betas)
        calc.add_observable("M", glc.spin("z"))
        # The contributions of clusters of 1, 2, ..., 8 spins, each at all β.
        samples.append([t, calc.run(threads=8).susceptibility("M").increments])
    data["Ising"][name] = samples

with open("result.json", "w") as f:
    json.dump(data, f)
