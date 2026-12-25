"""Krull, Drescher and Uhrig, Phys. Rev. B 86, 125113 (2012). Spin-1/2 ladders, Eq. (19).

    H/J⊥ᵉ = Σ_r even S_r^L·S_r^R + y Σ_r odd S_r^L·S_r^R
            + x Σ_r (S_r^L·S_{r+1}^L + S_r^R·S_{r+1}^R)
Here r counts the rungs, L and R are the legs, x = J∥/J⊥ᵉ and y = J⊥ᵒ/J⊥ᵉ. The uniform ladder
has y = 1. Series in x about isolated rungs, each in its singlet, for the ground-state energy
per rung (Table VI) and the hopping of one triplet excitation (Table VII).
"""
import json
import glc

def ladder(y, order, hopping=False):
    """Run the expansion for one y. A cell holds one rung if y = 1 and two otherwise."""
    strengths = [1] if y == 1 else [1, y]
    n = len(strengths)
    cell = glc.unit_cell([1])
    rungs = [[cell.add_site([r/n]), cell.add_site([r/n])] for r in range(n)]
    model = glc.model(cell, spin=0.5)
    for r, (left, right) in enumerate(rungs):
        model.add_exchange(left, right, [0], strengths[r])
        for spin, neighbour in zip(rungs[r], rungs[(r+1) % n]):
            model.add_exchange(spin, neighbour, [(r+1)//n], 1)

    # Exchange inside a rung is the unperturbed part. The rest is multiplied by x.
    calc = glc.local_product(model, blocks=rungs, order=order)
    if hopping:
        calc.add_excitations()
    return calc.run(threads=8)

# The paper stops at x¹⁷ for y = 1 and at x¹⁶ for the other ladders.
energy = {}
for y in [1, 1.1, 1.2, 1.3, 1.4, 1.5]:
    result = ladder(y, order=17 if y == 1 else 16)
    energy[f"y={y}"] = [2*c for c in result.energy.coefficients]  # per rung, two spins

# Table VII stops at x¹³ for y = 1.2. For y = 1 it goes on to x¹⁵. Those last two orders are not
# calculated here, because each one takes several times longer than the one before.
hopping = {}
for y in [1, 1.2]:
    n = 1 if y == 1 else 2
    amplitudes = []
    for (i, j, shift), series in ladder(y, order=13, hopping=True).hopping.items():
        # States 0, 1 and 2 are the triplet on the even rung, 3, 4 and 5 on the odd rung.
        # The three are equivalent, so keep the first of each.
        if i % 3 == j % 3 == 0:
            start, end = i//3, j//3
            distance = n*shift[0] + end - start  # in rungs
            amplitudes.append([start, end, distance, [c.real for c in series]])
    hopping[f"y={y}"] = amplitudes

with open("result.json", "w") as f:
    json.dump({"energy": energy, "hopping": hopping}, f)
