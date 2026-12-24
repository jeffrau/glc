"""Fig. 1 inset. Square-lattice XXZ moments at the isotropic point with J/2 = 1."""
import glc
import json

cell = glc.unit_cell([1,0], [0,1])
cell.add_site([0,0])
m = glc.model(cell, spin=0.5)
m.add_exchange(glc.neighbours(cell), [[-2,0,0], [0,-2,0], [0,0,-2]])
calc = glc.frequency_moments(m, order=14)
calc.add_observable("x", glc.spin([2,0,0]))  # Unit norm
r = calc.run(threads=1)
site = r.frequency_correlation("x", delta=[0,0]).real[::2]

# Per spin on a diagonal, sum over both signs of (j,j). Distance 2j cannot exceed order/2.
pairs = [r.frequency_correlation("x", delta=[j,j]).real[::2] for j in range(1,4)]
diagonal = [a + 2*sum(b) for a, *b in zip(site, *pairs)]

with open("result.json", "w") as f:
    json.dump({"site": site, "diagonal": diagonal}, f, indent=2, allow_nan=False)
