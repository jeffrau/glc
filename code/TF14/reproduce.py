"""Oitmaa and Coombs, J. Phys. C 14, 143 (1981), Tables 1, 2 and 4.

Ising model of spin S in a transverse field on the simple, body-centred and face-centred
cubic lattices, Eqs. (1) and (4),
    H = -(Δ/2S) Σ_i Sˣ_i - (J/S²) Σ_<ij> Sᶻ_i Sᶻ_j - (h/S) Σ_i Sᶻ_i.
The susceptibility to h at h = 0 is expanded in J. Two calculations with Δ = 1. At zero
temperature the series is expanded directly (Table 4). At βΔ = 1, 2, 5 and 10, χ is
calculated for a set of small J, and compare.py extracts the powers (Tables 1 and 2).
"""
import json
import numpy as np
import glc

vectors = {"sc": ([1, 0, 0], [0, 1, 0], [0, 0, 1]),
           "bcc": ([-1, 1, 1], [1, -1, 1], [1, 1, -1]),
           "fcc": ([0, 1, 1], [1, 0, 1], [1, 1, 0])}

# Zero temperature, about the state with every spin along x. A site is described by its lowest
# levels, labelled by the number m of units by which Sˣ is below S. They have energy mΔ/2S,
# and Sᶻ/S = (S⁺ + S⁻)/2S moves m by one. In a term of order J⁵ with two factors h, Sᶻ acts
# at most seven times on a site. Reaching m = 4 and returning takes eight, so m ≤ 3 is exact.
ground_state = {}
for S in [1, 2, 10]:
    m = np.arange(min(2*S + 1, 4))
    energy = np.diag(m/(2*S))
    raising = np.diag(np.sqrt(m[1:]*(2*S - m[1:] + 1)), 1)
    order_parameter = (raising + raising.T)/(2*S)
    for lattice in vectors:
        cell = glc.unit_cell(*vectors[lattice])
        site = cell.add_site([0, 0, 0])
        levels = glc.local_space(energy.tolist(), {"Sz/S": order_parameter.tolist()})
        model = glc.model(cell, sites={site: levels})
        for bond in glc.neighbours(cell):
            model.add_product(bond, "Sz/S", "Sz/S", -1)
        # GLC expands in the exchange, so J is set to one. The table also stops at order 5.
        calc = glc.local_product(model, order=5, algorithm="abstract_graphs")
        calc.add_static_response(glc.operator(site, "Sz/S"))
        chi = calc.run(threads=8).static_response(per="cell").susceptibility
        ground_state[f"{lattice},{S}"] = chi.coefficients

# Finite temperature, on clusters of up to `sites` sites. The values of J are Chebyshev points
# between -span and span, wide enough for the highest power to stand out from rounding errors.
betas = [1, 2, 5, 10]
thermal = {}
for lattice, S, sites, points, span in [("fcc", 1, 5, 18, 0.029), ("sc", 1, 5, 18, 0.029),
                                        ("bcc", 1, 5, 18, 0.077), ("fcc", 2, 4, 9, 0.017),
                                        ("fcc", 10, 2, 18, 0.032)]:
    couplings = span*np.cos(np.pi*(np.arange(points) + 1/2)/points)
    chi = []
    cell = glc.unit_cell(*vectors[lattice])
    cell.add_site([0, 0, 0])
    for J in couplings:
        model = glc.model(cell, spin=S, field=[1/(2*S), 0, 0])
        model.add_exchange(glc.neighbours(cell), [[0, 0, 0], [0, 0, 0], [0, 0, -J/S**2]])
        calc = glc.nlce(model, order=sites, betas=betas)
        calc.add_observable("Sz/S", glc.spin([0, 0, 1/S]))
        chi.append(calc.run(threads=8).susceptibility("Sz/S").at_order(sites))
    thermal[f"{lattice},{S}"] = {"sites": sites, "J": couplings.tolist(),
                                 "chi": np.real(chi).tolist()}

with open("result.json", "w") as f:
    json.dump({"ground state": ground_state, "beta": betas, "thermal": thermal}, f)
