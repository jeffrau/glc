"""Yanase, J. Phys. Soc. Jpn. 42, 1816 (1977), Table I and Fig. 1.

Spin-1/2 Ising model in a transverse field on the triangular and face-centred cubic lattices,
Eqs. (3) to (6),
    H = (Δ/2) Σ_i σᶻ_i + J Σ_<ij> σˣ_i σˣ_j - Σ_i F_i σˣ_i,
with Pauli matrices σ. The susceptibility of σˣ_i to F_j is expanded in J/Δ, Eq. (10). Its
second moment over the distance |R_i - R_j| gives the correlation exponent in compare.py.

By symmetry the moment of |R|² is the number of dimensions times that of its component along
one direction. So only the susceptibility between whole planes of spins is needed (rows in two
dimensions). At zero temperature the series is expanded directly. At nonzero temperature the
susceptibility is calculated for a set of small J.
"""
import json
from math import radians, sqrt, tan
import numpy as np
import glc

# The first vector leads from one plane to the next. The others lie in the plane.
vectors = {"tri": ([1/2, sqrt(3)/2], [1, 0]),
           "fcc": ([1, 0, 1], [0, 1, 1], [0, 1, -1])}

def ising_model(lattice, J, Delta):
    """In terms of S = σ/2, H = -Δ Σ_i Sˣ_i - 4J Σ_<ij> Sᶻ_i Sᶻ_j.

    The spin axes x and z are exchanged, and Δ and J have the opposite sign. The sign of Δ is a
    rotation. The sign of J changes the sign of the odd orders at every distance. The exponent
    depends only on ratios at the same order, so it stays the same.
    """
    cell = glc.unit_cell(*vectors[lattice])
    cell.add_site([0]*len(vectors[lattice]))
    model = glc.model(cell, spin=0.5, field=[Delta, 0, 0])
    model.add_exchange(glc.neighbours(cell), [[0, 0, 0], [0, 0, 0], [0, 0, -4*J]])
    return model

# Zero temperature, about the state with every spin along the field, with Δ = 1. GLC expands in
# the exchange, so J is set to one. The paper also stops at order 7. There the susceptibility
# reaches seven planes away, and the wavevectors j/14 with j = 0 to 7 separate the distances.
ground_state = {}
for lattice in vectors:
    ground_state[lattice] = []
    for j in range(8):
        calc = glc.high_field(ising_model(lattice, 1, 1), order=7, algorithm="abstract_graphs")
        wavevector = [j/14] + [0]*(len(vectors[lattice]) - 1)
        calc.add_static_response(glc.spin([0, 0, 2]), wavevector=wavevector)
        chi = calc.run(threads=8).static_response().susceptibility
        ground_state[lattice].append(chi.coefficients)

# Nonzero temperature, for the curves n = 4 of Fig. 1. A cluster of m sites first contributes
# at order J^(m-1), so clusters of up to five sites give the powers up to J⁴ exactly. They
# reach four planes away, so it is enough to number the planes 0 to 7 and start again. The
# horizontal axis of the figure is θ = arccot(βΔ/2). Its right end is Δ = 0, where only βJ
# matters and β is set to one. The values of J are Chebyshev points, close enough to zero for a
# polynomial of degree 14.
angles = [20, 30, 40, 50, 60]
couplings = 0.036*np.cos(np.pi*(np.arange(15) + 1/2)/15)
thermal = {}
for lattice in vectors:
    thermal[lattice] = {}
    for Delta, betas in [(1, [2/tan(radians(theta)) for theta in angles]), (0, [1])]:
        chi = []
        for J in couplings:
            repeats = [8] + [1]*(len(vectors[lattice]) - 1)
            planes, _ = glc.supercell(ising_model(lattice, J, Delta), repeats)
            calc = glc.nlce(planes, betas=betas, order=5)
            for u, site in enumerate(planes.cell.sites):
                calc.add_expectation(f"plane {u}", glc.spin([0, 0, 2], site=site))
                calc.add_susceptibility("plane 0", f"plane {u}")
            result = calc.run(threads=8)
            chi.append([np.real(result.susceptibility("plane 0", f"plane {u}").at_order(5)).tolist()
                        for u in range(8)])
        # Indices: value of J, distance in planes, temperature.
        thermal[lattice][f"Delta={Delta}"] = chi

with open("result.json", "w") as f:
    json.dump({"ground state": ground_state, "theta": angles, "J": couplings.tolist(),
               "thermal": thermal}, f)
