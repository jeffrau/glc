"""Stolze and Brandt, Table 1. Square-lattice XYZ spin moments."""
import glc
import json

cell = glc.unit_cell([1,0], [0,1])
cell.add_site([0,0])
data = {}
# Fix Jx = 1. Eleven values per axis separate every power through ten.
for y in range(-5, 6):
    for z in range(-5, 6):
        m = glc.model(cell, spin=.5)
        # The source uses −Jₐ σᵃ σᵃ / 2 and measures Pauli z.
        m.add_exchange(glc.neighbours(cell), [[-2,0,0], [0,-2*y,0], [0,0,-2*z]])
        c = glc.frequency_moments(m, order=10)
        c.add_observable("z", glc.spin([0,0,2]))
        r = c.run(threads=1)
        # Symmetry reduces displacements to 0 ≤ i ≤ j and i+j ≤ 5.
        data[f"{y},{z}"] = {f"{i},{j}": r.frequency_correlation("z", delta=[i,j]).real
                            for i in range(3) for j in range(i,6-i)}

with open("result.json", "w") as f:
    json.dump(data, f, allow_nan=False)
