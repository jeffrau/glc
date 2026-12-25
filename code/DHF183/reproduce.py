"""Fouet et al., Phys. Rev. B 73, 214405 (2006), Eq. (2) and Appendices B, C and E.

Frustrated spin-1/2 ladder in a field H. Rung n has S_n = S_{n,1} + S_{n,2} and D_n = S_{n,1} - S_{n,2}.
    ℋ = Σ_n [S_{n,1}·S_{n,2} - H (Sᶻ_{n,1} + Sᶻ_{n,2})] + J Σ_n S_n·S_{n+1} + (δJ/2) Σ_n D_n·D_{n+1}.
The exchange is J1 = J + δJ/2 along the legs and J2 = J - δJ/2 on the diagonals. Expansion in δJ
through second order at the paper's J = 5/8. The term with J belongs to the unperturbed part.
It acts only between triplets.
"""
import json
import glc

J = 5/8

def ladder(rungs, links, H):
    """Rungs with the given exchange. Each link (m, n, on) joins two rungs, with δJ on or off."""
    model = glc.model(field=[0, 0, H])
    spins = [[model.add_spin(0.5, [0]), model.add_spin(0.5, [0])] for _ in rungs]
    for (a, b), exchange in zip(spins, rungs):
        model.add_exchange(a, b, [0], exchange)
    unperturbed = {}
    for m, n, on in links:
        for i in range(2):
            for j in range(2):
                # The exchange is J + slope·δJ. GLC starts from J and scales the rest.
                slope = (1/2 if i == j else -1/2) if on else 0
                bond = model.add_exchange(spins[m][i], spins[n][j], [0], J + slope)
                unperturbed[bond] = J
    # All rungs form one block, so its unperturbed states include J between the rungs.
    return glc.local_product(model, blocks=[sum(spins, [])], order=2, reference_exchanges=unperturbed)

# Singlets on every rung, and one Sᶻ = 1 triplet among them (a magnon). At second order δJ creates
# or removes a pair on one link, and the pair feels the magnon only on a neighbouring rung. A ring
# of four rungs has room for all of this, so its energies are those of the infinite ladder.
# A field below 1 keeps the singlets lowest and only shifts the magnon energy, by -H.
ring = ladder([1, 1, 1, 1], [(0, 1, True), (1, 2, True), (2, 3, True), (3, 0, True)], H=0.4)
# Levels 1 and 2 of this ring have triplets on all four rungs. They lie below the single magnon
# only because the ring is so short. Levels 3 to 6 are the magnon on each of the four rungs.
ring.add_excitations(levels=[[3, 4, 5, 6]])
ring = ring.run()

# Two neighbouring singlets between Sᶻ = 1 triplets (the spinon of Appendix B), with δJ on the
# link between the singlets. The weaker end rungs and the field make this the ground state. The
# end rungs stay triplets and the total Sᶻ is conserved, so neither choice enters the δJ² term.
spinon = ladder([0.8, 1, 1, 0.8], [(0, 1, False), (1, 2, True), (2, 3, False)], H=1.2).run()

# Near half magnetization the ladder becomes an XXZ chain, Eq. (4). Its expansion parameter is
# δJ/J, the transverse over the longitudinal exchange. Both are 1 here, and GLC scales the first.
chain = glc.model()
up, down = chain.add_spin(0.5, [0]), chain.add_spin(0.5, [0.5])
chain.add_exchange(up, down, [0], 1)
chain.add_exchange(down, up, [1], 1)
neel = glc.ising(chain, axes=[[0, 0, 1], [0, 0, -1]], order=2)
neel.add_observable("Sz", glc.spin("z", site=up))
neel = neel.run()

data = {"ring": ring.energy_per_cell.coefficients,
        "magnon": [branch["energy"] for branch in ring.band_branches([[0]])[0]["branches"]],
        "spinon": spinon.energy_per_cell.coefficients,
        "Sz": neel.expectation("Sz", per="cell").coefficients}
with open("result.json", "w") as f:
    json.dump(data, f)
