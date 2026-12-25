"""Zheng, Oitmaa and Hamer, Phys. Rev. B 43, 8321 (1991), Tables I and II.

Spin-1/2 and spin-1 antiferromagnet on the square lattice, Eq. (2.1),
    H = Σ_<lm> [Sᶻ_l Sᶻ_m + x (Sˣ_l Sˣ_m + Sʸ_l Sʸ_m)] + h1 Σ_l Sᶻ_l + h2 Σ_m Sᶻ_m,
with l and m on the even and odd sublattices, expanded in x about the Néel state at
h1 = h2 = 0. Energy, staggered magnetization, longitudinal susceptibility for the staggered
field h1 = -h2 = h, transverse susceptibility for a uniform field along x, and energy gap
of one magnon.

Turning every spin of one sublattice by π about x changes the sign of Sʸ and Sᶻ there.
The Néel state becomes a ferromagnet with one site per cell, the staggered field along z
becomes uniform, and the uniform field along x stays uniform.
"""
import json
import glc

cell = glc.unit_cell([1, 0], [0, 1])
cell.add_site([0, 0])

data = {}
# The paper has one more term in each susceptibility, except the transverse one for spin 1.
for name, spin, order in [("square_half", 1/2, 14), ("square_one", 1, 12)]:
    model = glc.model(cell, spin=spin)
    model.add_exchange(glc.neighbours(cell), [[1, 0, 0], [0, -1, 0], [0, 0, -1]])

    def expansion(n):
        # The highest orders have more than the default limit of 100,000 clusters.
        return glc.ising(model, axes=[[0, 0, 1]], order=n, algorithm="sites", symmetry=True,
                         limits={"max_clusters": 2_000_000})

    calc = expansion(order)
    calc.add_observable("M", glc.spin("z"))
    result = calc.run(threads=8)
    series = {"energy": result.energy, "moment": result.expectation("M")}

    for quantity, axis in [("parallel", "z"), ("perpendicular", "x")]:
        calc = expansion(order - 2)
        calc.add_static_response(glc.spin(axis))
        series[quantity] = calc.run(threads=8).static_response().susceptibility

    calc = expansion(10)
    calc.add_excitations()
    series["mass"] = calc.run(threads=8).band_series([0, 0])  # at k = 0

    data[name] = {quantity: s.coefficients for quantity, s in series.items()}

with open("result.json", "w") as f:
    json.dump(data, f)
