"""He, Hamer and Oitmaa, J. Phys. A 23, 1775 (1990), Table 1.

Ising model in a transverse field on the square and triangular lattices, Eq. (2.2),
    H = Σ_i [1 - σ₃(i)] - x Σ_<ij> σ₁(i) σ₁(j) - h Σ_i σ₁(i),
with Pauli matrices σ. The field h points along the ordering axis. Expanded in x at h = 0
about the state with every σ₃ = 1. Ground-state energy, gap and susceptibility to h.
"""
import json
from math import sqrt
import glc

vectors = {"square": [0, 1], "tri": [1/2, sqrt(3)/2]}
# Highest power of x for each quantity. The paper goes to 16 (square) and 14 (triangular)
# for the energy and susceptibility, and to 13 and 12 for the gap.
orders = {"square": dict(energy=16, gap=13, chi=13), "tri": dict(energy=14, gap=12, chi=12)}

data = {}
for lattice, order in orders.items():
    cell = glc.unit_cell([1, 0], vectors[lattice])
    cell.add_site([0, 0])
    # With S = σ/2 the transverse field is 2 and the exchange is -4x. GLC expands in the
    # exchange, so x is set to one. The constant 1 per site is added in compare.py.
    model = glc.model(cell, spin=0.5, field=[0, 0, 2])
    model.add_exchange(glc.neighbours(cell), [[-4, 0, 0], [0, 0, 0], [0, 0, 0]])

    def expansion(quantity):
        # The longest series need 18 million clusters, above the default limit of 100,000.
        # Clusters with the same graph are solved once and kept, in up to 0.8 GB of memory
        # where the default is 64 MB. Three of the runs take about half an hour each.
        return glc.ising(model, axes=[[0, 0, 1]], order=order[quantity], algorithm="sites",
                         symmetry=True, limits={"max_clusters": 30_000_000,
                                                "kernel_cache_bytes": 2 * 1024**3})

    energy = expansion("energy").run(threads=8).energy.coefficients

    calc = expansion("gap")
    calc.add_excitations(momenta=[[0, 0]])  # the gap is at zero momentum
    gap = calc.run(threads=8).band_series([0, 0]).coefficients

    calc = expansion("chi")
    calc.add_static_response(glc.spin([2, 0, 0]))  # σ₁
    chi = calc.run(threads=8).static_response().susceptibility.coefficients

    data[lattice] = {"energy": energy, "gap": gap, "chi": chi}

with open("result.json", "w") as f:
    json.dump(data, f)
