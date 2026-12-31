"""Zheng, Oitmaa and Hamer, Phys. Rev. B 71, 184440 (2005), Tables I and II and Fig. 2.

Spin-1/2 antiferromagnet on the square and simple cubic lattices,
    H = Σ_<ij> [Sᶻ_i Sᶻ_j + λ (Sˣ_i Sˣ_j + Sʸ_i Sʸ_j)],
expanded in λ about the Néel state. Magnon dispersion, equal-time structure factors
and one-magnon spectral weight.

Rotating every spin of one sublattice by π about y turns the Néel state into a
ferromagnet with one site per cell: Sˣ and Sᶻ change sign there and Sʸ does not. So
Sʸ keeps its momentum k, and Sᶻ at k becomes Sᶻ at k - Q, with Q = (π, π) or (π, π, π).
"""
import json
from math import pi
import glc

# Highest order for each quantity. Tables I and II end at 14 and 10, respectively.
lattices = {
    "square": (2, dict(dispersion=14, transverse=12, longitudinal=12, weight=10)),
    "cubic": (3, dict(dispersion=10, transverse=9, longitudinal=10, weight=8)),
}
data = {}
for lattice, (dim, order) in lattices.items():
    cell = glc.unit_cell(*[[int(i == j) for j in range(dim)] for i in range(dim)])
    cell.add_site([0]*dim)
    model = glc.model(cell, spin=0.5)
    model.add_exchange(glc.neighbours(cell), [[-1, 0, 0], [0, 1, 0], [0, 0, -1]])

    def expansion(quantity, **options):
        limits = {"max_clusters": 4_000_000}
        if dim == 2 and quantity == "dispersion":
            # Allow space for the 15-site inventory and exact hopping kernels.
            limits = {"max_support_workspace_bytes": 16 << 30, "kernel_cache_bytes": 2 << 30}
        return glc.ising(model, axes=[[0, 0, 1]], order=order[quantity], algorithm="sites",
                         symmetry=True, limits=limits, **options)

    # The tables use k = (π, π), (π, 0) and (π/2, π/2), and the same in three dimensions.
    # Momenta are in units of 2π.
    k_points = [[1/2]*dim, [1/2] + [0]*(dim-1), [1/4]*dim]

    calc = expansion("dispersion", arithmetic="rational")
    calc.add_excitations()
    result = calc.run(threads=8)
    dispersion = [result.band_series(k).coefficients_text for k in k_points]
    if dim == 2:
        # Only even powers occur. Convert to floating point for the Fig. 2 continuation.
        hopping = [[r, [float(t) for t in c[::2]]] for (_, _, r), c in result.hopping.items()]
    # Second derivative along kx at k = 0, with kx in radians.
    branch, = result.branches([0]*dim, direction=[1/(2*pi)] + [0]*(dim-1))

    calc = expansion("transverse")
    calc.add_static_structure_factor({"Sy": glc.spin("y")})
    result = calc.run(threads=8)
    transverse = [result.variance("Sy", momentum=k).coefficients for k in k_points]
    transverse_pairs = [[r, [c.real for c in series]]
                        for r, series in result.connected_correlations("Sy", "Sy").items()]

    calc = expansion("longitudinal")
    calc.add_static_structure_factor({"Sz": glc.spin("z")})
    result = calc.run(threads=8)
    longitudinal = [result.variance("Sz", momentum=[x - 1/2 for x in k]).coefficients
                    for k in k_points]
    longitudinal_pairs = [[r, [c.real for c in series]]
                          for r, series in result.connected_correlations("Sz", "Sz").items()]

    # A line of 24 momenta along kx through Q gives the q² coefficient.
    line = [[1/2 + j/24] + [1/2]*(dim-1) for j in range(24)]
    calc = expansion("weight")
    calc.add_excitations(momenta=line + k_points[1:])  # line[0] is k_points[0]
    calc.add_dynamical_structure_factor({"Sy": glc.spin("y")})
    result = calc.run(threads=8)
    weight = [result.one_particle_weight("Sy", momentum=k).coefficients for k in k_points]
    weight_line = [result.one_particle_weight("Sy", momentum=k).coefficients for k in line]

    data[lattice] = {"dispersion": dispersion, "curvature": branch.curvature.coefficients,
                     "transverse": transverse, "transverse pairs": transverse_pairs,
                     "longitudinal": longitudinal, "longitudinal pairs": longitudinal_pairs,
                     "weight": weight, "weight line": weight_line}

data["square"]["hopping"] = hopping
with open("result.json", "w") as f:
    json.dump(data, f)
