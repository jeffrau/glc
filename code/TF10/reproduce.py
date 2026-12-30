"""Yanase, Takeshige and Suzuki, J. Phys. Soc. Jpn. 41, 1108 (1976), Table II.

Spin-1/2 Ising model in a transverse field on the face-centred cubic lattice,
    H = (Δ/2) Σ_i σᶻ_i - J Σ_<ij> σˣ_i σˣ_j - F Σ_i σˣ_i,
with Pauli matrices σ. The susceptibility to F at F = 0 is expanded in J/Δ, Eq. (12),
    χ = (2/Δ) Σ_n χ_n(βΔ) (J/Δ)ⁿ.
Eq. (3) of the paper has +J. The positive coefficients in its Table II are those of the
ferromagnet, which is -J, since Eqs. (12) to (14) leave out the factor (-1)ⁿ of Eq. (9).

Two calculations with Δ = 1. At zero temperature the series is expanded directly. At
βΔ = 1, 2, 4 and 6, χ is calculated for a set of small J, and compare.py extracts the powers.
"""
import json
import numpy as np
import glc

cell = glc.unit_cell([0, 1, 1], [1, 0, 1], [1, 1, 0])
cell.add_site([0, 0, 0])

def ising_model(J):
    """In terms of S = σ/2. The sign of the transverse field plays no role."""
    model = glc.model(cell, spin=0.5, field=[0, 0, 1])
    model.add_exchange(glc.neighbours(cell), [[-4*J, 0, 0], [0, 0, 0], [0, 0, 0]])
    return model

# Zero temperature, about the state with every spin along the field. GLC expands in the exchange, so J is
# set to one. The paper also stops at order 7. There are over 100,000 clusters. max_clusters adds a count
# limit to the workspace budget.
calc = glc.ising(ising_model(1), axes=[[0, 0, 1]], order=7, algorithm="sites", symmetry=True,
                 limits={"max_clusters": 2_000_000})
calc.add_static_response(glc.spin([2, 0, 0]))  # σˣ
ground_state = calc.run(threads=8).static_response().susceptibility.coefficients

# Finite temperature. A cluster of m sites first contributes at order J^(m-1), so clusters of
# up to six sites give χ exactly through J⁵. The 21 values of J are Chebyshev points.
betas = [1, 2, 4, 6]
couplings = 0.026*np.cos(np.pi*(np.arange(21) + 1/2)/21)
chi = []
for J in couplings:
    calc = glc.nlce(ising_model(J), order=6, betas=betas)
    calc.add_observable("σx", glc.spin([2, 0, 0]))
    chi.append(calc.run(threads=8).susceptibility("σx").at_order(6))

# For powers six and seven use two grids, retaining the increments separately.
grids = []
for width in (.026, .020):
    Jgrid = width*np.cos(np.pi*(np.arange(21) + 1/2)/21)
    terms = []
    for J in Jgrid:
        calc = glc.nlce(ising_model(J), order=8, betas=betas)
        calc.add_observable("σx", glc.spin([2, 0, 0]))
        terms.append(calc.run(threads=1).susceptibility("σx").increments)
    grids.append({"J": Jgrid.tolist(), "increments": np.real(terms).tolist()})

with open("result.json", "w") as f:
    json.dump({"ground state": ground_state, "beta": betas, "J": couplings.tolist(),
               "chi": np.real(chi).tolist(), "grids": grids}, f)
