"""Koga, Kawakami and Sigrist, J. Phys. Soc. Jpn. 72, 938 (2003), cond-mat/0211419, Eqs. (4), (5).

Spin-1 Shastry-Sutherland model with single-ion anisotropy, Eq. (1),
    H = Σ_(ij) J_ij S_i·S_j + D Σ_i (Sᶻ_i)²,
with J on the dimers, J' between the dimers of a chain and J'' between chains, as in Fig. 1.
Energy per spin of two Néel states. H0 is the Ising exchange with the anisotropy, and λ
multiplies the transverse exchange. Through λ³.
    Néel I   Horizontal dimers ↑↑ and vertical dimers ↓↓.
    Néel II  Along a chain, horizontal ↑↓, vertical ↑↑, horizontal ↓↑, vertical ↓↓.
Units J = 1. J' = 1 and D = -1.2, as in Fig. 6.
"""
import json
import glc

J1, D = 1, -1.2  # J1 is J' and J2 is J''
up, down = [0, 0, 1], [0, 0, -1]
Sz = glc.spin_components()[2]

# Spins of the dimers along one repeat of a chain: left and right, then upper and lower.
phases = {1: [up, up, down, down],
          2: [up, down, up, up, down, up, down, down]}

data = {}
for phase, spins in phases.items():
    # Horizontal and vertical dimers alternate along x, one unit apart. The next chain is shifted
    # by one unit, so each vertical dimer lies between two horizontal ones. In Néel II this makes
    # the vertical dimers above and below a horizontal one opposite, which the denominators
    # E_II,1 and E_II,2 of Eq. (5) need. Fig. 5 draws them parallel.
    dimers = len(spins)//2
    cell = glc.unit_cell([dimers, 0], [1, 1.2])
    sites = [cell.add_site(r) for x in range(0, dimers, 2)
             for r in ([x - 1/4, 0], [x + 1/4, 0], [x + 1, 1/4], [x + 1, -1/4])]

    for sample, J2 in [(1, 0.25), (2, 0.5), (3, 0.75)]:
        model = glc.model(cell, spin=1)
        for site in sites:
            model.set_onsite(site, D*Sz**2)
        # At these positions the three shortest distances are the J, J' and J'' bonds.
        for shell, J in enumerate([1, J1, J2], start=1):
            model.add_exchange(glc.neighbours(cell, shell=shell), J)

        # Néel I has the lower Ising energy for J'' > 1/2. Néel II is then metastable, and
        # GLC expands about it only when told to.
        metastable = phase == 2 and J2 > 0.5
        calc = glc.ising(model, axes=spins, order=3,
                         reference_branch="formal" if metastable else None)
        data[f"orthogonal_{phase}_{sample}"] = calc.run().energy.coefficients

with open("result.json", "w") as f:
    json.dump(data, f)
