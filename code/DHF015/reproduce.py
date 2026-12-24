"""Table I. Irreducible two-flip interaction of the transverse-field Ising chain."""
import json

import glc

cell = glc.unit_cell([1])
a = cell.add_site([0])
model = glc.model(cell, spin=0.5, field=[2, 0, 0])  # σˣ = 2Sˣ.
j = [[0, 0, 0], [0, 0, 0], [0, 0, -4]]  # −σᶻσᶻ = −4 SᶻSᶻ.
model.add_exchange(glc.neighbours(cell), j)
calc = glc.high_field(model, order=6)
calc.add_two_particle(momenta=[], evaluate_at=0.2)  # Compare the interaction in real space.
pairs = calc.run(threads=2).two_particle
entries = []
for (row, column, shift), series in pairs.interaction.items():
    # Keep the two pair separations and the translation between pair anchors.
    entries.append(dict(row=row, column=column, shift=shift,
                        coefficients=[[z.real, z.imag] for z in series]))
data = dict(order=pairs.order, entries=entries)

with open("result.json", "w") as f:
    json.dump(data, f, indent=2, allow_nan=False)
