"""Barnes, Phys. Rev. B 67, 024412 (2003), Appendix. Two-leg spin-1/2 ladder, Eq. (A7),

    H = J⊥ Σ_i [S_{i,1}·S_{i,2} + α (S_{i,1}·S_{i+1,1} + S_{i,2}·S_{i+1,2})],
where i counts the rungs. Energy ω(k) of one magnon in powers of α through α⁶, about
isolated rungs that are each in their singlet. J⊥ = 1.
"""
import json
import glc

cell = glc.unit_cell([1])
leg1, leg2 = cell.add_site([0]), cell.add_site([0])
model = glc.model(cell, spin=0.5)
model.add_exchange(leg1, leg2, [0], 1)
model.add_exchange(leg1, leg1, [1], 1)
model.add_exchange(leg2, leg2, [1], 1)

# The rungs are the unperturbed blocks. The leg exchange is multiplied by α.
calc = glc.local_product(model, blocks=[[leg1, leg2]], order=6)
calc.add_excitations()

# Order n contains cos(lk) with l ≤ n, so 13 momenta fix every coefficient through α⁶.
momenta = [[i/13] for i in range(13)]
bands = calc.run().band_branches(momenta)

# The magnon is the triplet, three degenerate states at each momentum.
energy = [branch["energy"] for band in bands
          for branch in band["branches"] if branch["multiplicity"] == 3]

with open("result.json", "w") as f:
    json.dump({"momenta": momenta, "energy": energy}, f)
