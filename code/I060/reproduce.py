"""Ghioldi et al., Phys. Rev. B 91, 134423 (2015), arXiv:1411.5298, Table I, column "Series".

Spin-1/2 XXZ antiferromagnet on the triangular lattice, Eq. (1),
    H = Σ_<ij> [J (Sˣ_i Sˣ_j + Sʸ_i Sʸ_j) + Jᶻ Sᶻ_i Sᶻ_j],   α = Jᶻ/J between 0 and 1.
Moment per spin of the 120° state in the xy plane, through λ¹¹. Every spin has its own axes, with
z along its moment. The Ising terms along these axes are unperturbed and λ multiplies the rest.
The paper also adds an ordering field t(1 - λ), which vanishes at λ = 1, and does not give t. Here
t = 0, so only the values at λ = 1 can be compared. Units J = 1.
"""
import json
from math import sqrt
import glc

cell = glc.unit_cell([1, 0], [1/2, sqrt(3)/2])
site = cell.add_site([0, 0])
c, s = -1/2, sqrt(3)/2  # cos 120° and sin 120°

data = {}
for alpha in [0, 0.4, 0.6, 0.8, 1]:
    model = glc.model(cell, spin=0.5)
    # Along these three bonds the moment turns by +120°. The local x axis lies in the plane of
    # the moments and the local y axis is the paper's z axis. One site per cell is then enough.
    for bond in ([1, 0], [-1, 1], [0, -1]):
        model.add_exchange(site, site, bond, [[c, 0, -s], [0, alpha, 0], [s, 0, c]])

    # Order 11 has 2.2 million clusters, above the default limit of 100,000.
    calc = glc.ising(model, axes=[[0, 0, 1]], order=11, algorithm="sites", symmetry=True,
                     limits={"max_clusters": 2_500_000})
    calc.add_observable("moment", glc.spin("z"))
    data[alpha] = calc.run(threads=8).expectation("moment").coefficients

with open("result.json", "w") as f:
    json.dump(data, f)
