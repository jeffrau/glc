"""Honecker, Kaulke and Schotte, Eur. Phys. J. B 15, 423 (2000), cond-mat/9910318. Appendix A.

Ferromagnetic spin-1/2 chains (J < 0) coupled by an antiferromagnetic J', Eq. (2.1) with
Δ_1 = Δ_2 = Δ, each bond counted once:
    H = J Σ [Δ Sᶻ Sᶻ + (S⁺ S⁻ + S⁻ S⁺)/2] along the chains
      + J' Σ [the same] between chains  -  h Σ Sᶻ.
    tube   three chains, each coupled to the other two, Eqs. (A.1) and (A.2)
    bulk   chains on a triangular lattice, Eqs. (A.3) and (A.4)
Expansion in 1/Δ about the Ising state with magnetization 1/3, two chains up and one down, for
one more spin flipped up or down. Energies are in units of |J|Δ.
"""
import json
from math import sqrt
import glc

data = {}
for geometry, order in [("tube", 6), ("bulk", 4)]:
    if geometry == "tube":
        cell = glc.unit_cell([1])
        chains = [cell.add_site([0]) for _ in range(3)]
        along = [1]
        between = [cell.bond(chains[i], chains[j], [0]) for i, j in [(0, 1), (1, 2), (2, 0)]]
        neighbours = 2  # chains next to each chain
    else:
        # Three chains per cell. The spacing along the chains, 2, is longer than between them, 1,
        # so that the nearest neighbours are the pairs coupled by J'.
        cell = glc.unit_cell([3/2, sqrt(3)/2, 0], [0, sqrt(3), 0], [0, 0, 2])
        chains = [cell.add_site([n, 0, 0]) for n in range(3)]
        along = [0, 0, 1]
        between = glc.neighbours(cell)
        neighbours = 6

    for Jp in [1/6, 1/3, 1/2, 1]:  # J'/|J|
        # In the Ising limit this state is stable for 0 < h < neighbours J'/2. The field only
        # shifts the energies. A third of the way up, flips up and down are not degenerate.
        h = neighbours*Jp/6
        model = glc.model(cell, spin=0.5, field=[0, 0, h])
        for chain in chains:
            model.add_exchange(chain, chain, along, -1)
        model.add_exchange(between, Jp)

        # GLC multiplies the transverse exchange by 1/Δ.
        calc = glc.ising(model, axes=[[0, 0, 1], [0, 0, 1], [0, 0, -1]], order=order,
                         algorithm="sites")
        calc.add_excitations()
        # At k = 0. Two branches have an up spin flipped, near energy 1 + h. The lower one is
        # antisymmetric in the two up chains. The highest branch has the down spin flipped.
        branches = calc.run().branches([0]*len(along))
        energies = sorted(branch.energy.coefficients for branch in branches)
        data[f"{geometry}{Jp}"] = {"h": h, "down": energies[0], "up": energies[-1]}

with open("result.json", "w") as f:
    json.dump(data, f)
