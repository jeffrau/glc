"""Square-lattice J₁–J₂ Heisenberg model. Eq. (2) gives Cv/(N kB) at β²."""
import json
from fractions import Fraction
import glc

cell = glc.unit_cell([1,0], [0,1])
cell.add_site([0,0])
heat = []
# Three ratios determine the quadratic. The last pair tests the fitted exchanges.
for J1, J2 in [(1,1), (1,2), (1,3), (Fraction(5,4), Fraction(119,20))]:
    model = glc.model(cell, spin=0.5)
    model.add_exchange(glc.neighbours(cell), J1)
    model.add_exchange(glc.neighbours(cell, shell=2), J2)
    result = glc.high_temperature(model, order=2, arithmetic="rational").run()
    heat.append([str(J1), str(J2), result.heat_capacity(per="site").coefficients_text])

with open("result.json", "w") as f:
    json.dump(heat, f, indent=2, allow_nan=False)
