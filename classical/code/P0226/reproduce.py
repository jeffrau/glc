"""English, Hunter and Domb, J. Phys. A 12, 2111 (1979), Tables 1 to 3.

Classical vector model on the fcc lattice at zero field, Eq. (1.1),
    H = -J Σ_<ij> σ_i·σ_j,
where σ is a unit vector with D components and each bond counts once. The paper does not say
either, but both follow from its first term, 3K²/D. High-temperature series for the free
energy in K = J/kT.
"""
import json
import glc
import glc.experimental as ex

cell = glc.unit_cell([0, 1, 1], [1, 0, 1], [1, 1, 0])
cell.add_site([0, 0, 0])

data = {}
for D in range(1, 10):
    model = glc.model(cell, spin=glc.classical_spin(D))
    model.add_exchange(glc.neighbours(cell), -1)
    # The paper gives K¹² for any D and K¹³ for D = 3.
    calc = ex.renormalized_high_temperature(model, order=13 if D == 3 else 12, arithmetic="rational")
    data[D] = [str(c) for c in calc.run(threads=8).log_partition().coefficients]

with open("result.json", "w") as f:
    json.dump(data, f)
