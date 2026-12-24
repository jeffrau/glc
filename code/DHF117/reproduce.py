"""Tetrahedral chain, Eqs. (1), (6) and (9). P₁ = P₂ = 1 in the dimer phase."""
import json
import glc

cell = glc.unit_cell([1])
a, b = cell.add_site([0]), cell.add_site([.5])
model = glc.model(cell, spin=1)  # Conserved edge spins. Set a = J₂/J₁ = 0.
model.add_exchange(a, b, [0], 1)
model.add_exchange(b, a, [1], 1)  # Expansion variable b = J₃/J₁.
calc = glc.local_product(model, blocks=[[a,b]], order=7)
calc.add_excitations()
r = calc.run(threads=1)

# Also check the original four spin-½ sites without restricting the edge spins.
ring = glc.unit_cell([1])
sites = [ring.add_site([i/4]) for i in range(4)]
tube = glc.model(ring, spin=0.5)
for u in sites[::2]:
    for v in sites[1::2]:
        tube.add_exchange(u, v, [0], 1)
        tube.add_exchange(v, u, [1], 1)
check = glc.local_product(tube, blocks=[sites], order=4)
check.add_excitations()
control = check.run(threads=1)

with open("result.json", "w") as f:
    json.dump([r.to_dict(), control.to_dict()], f, allow_nan=False)
