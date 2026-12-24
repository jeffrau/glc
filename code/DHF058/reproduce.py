"""Quadrumer chain, Eqs. (5), (7) and (8). Set J′ = 1, j₁ = λ and j₂ = tλ."""
import json

import glc

cell = glc.unit_cell([1])
# The four spins share a cell coordinate in the dispersion convention of Eq. (5).
square = [cell.add_site([0]) for _ in range(4)]
samples = []
# Six ratios determine a quintic. Reserve the last ratio to check it.
for t in (0, 1, -1, 0.5, -0.5, 0.75, -0.375):
    model = glc.model(cell, spin=0.5)
    perimeter = [model.add_exchange(square[i], square[(i + 1) % 4], [0], 1) for i in range(4)]
    if t:
        model.add_exchange(square[0], square[2], [0], t)
    model.add_exchange(square[2], square[0], [1], 1)

    # Only the perimeter belongs to H₀. The diagonal and intercell link both scale with λ.
    calc = glc.local_product(model, blocks=[square], strong=perimeter, order=5)
    calc.add_excitations()
    result = calc.run(threads=3)  # Share the fifth-order clusters as in the timing run.
    # k = 0, π, π/2 and π/3 separate the four harmonics in Eq. (5).
    bands = result.band_branches([[0], [0.5], [0.25], [1/6]])
    samples.append(dict(t=t, bands=bands))

with open("result.json", "w") as f:
    json.dump(samples, f, indent=2, allow_nan=False)
