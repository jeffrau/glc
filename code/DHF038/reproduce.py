"""Koga and Kawakami, Phys. Rev. Lett. 84, 4461 (2000). Shastry-Sutherland model, Fig. 3.

Spin 1/2 on the square lattice, divided into plaquettes as in Fig. 2,
    H = J' [Σ S_i·S_j + λ Σ Γ_ij S_i·S_j].
The first sum runs over the sides of the plaquettes. The second runs over the bonds between
plaquettes, with Γ = 1 on the square lattice and Γ = J/J' on the diagonals. At λ = 1 this is
the Shastry-Sutherland model. The paper's α is J'/J.

Series in λ at fixed J/J', with J' = 1, for the staggered susceptibility through λ⁴ and for
the triplet gap at k = 0 through λ⁵.
"""
import csv
import json
import glc

# One plaquette per cell. a, b, c, d go round it, starting at the upper left in Fig. 2 (y down).
cell = glc.unit_cell([2, 0], [0, 2])
a, b, c, d = [cell.add_site(r) for r in ([0, 0], [1, 0], [1, 1], [0, 1])]

# The values of J/J' at which the paper's two curves were read.
with open("reference.csv") as f:
    points = [(row["observable"], row["ratio"]) for row in csv.DictReader(f)]

data = {"susceptibility": {}, "gap": {}}
for observable, ratio in points:
    model = glc.model(cell, spin=0.5)
    model.add_exchange(glc.neighbours(cell), 1)
    if float(ratio):
        # Diagonals to the next plaquette along x and along y.
        model.add_exchange(b, d, [1, 0], float(ratio))
        model.add_exchange(c, a, [0, 1], float(ratio))

    # The plaquettes are unperturbed. Every bond between them is multiplied by λ.
    # Lattice symmetry only makes the calculation shorter.
    calc = glc.local_product(model, blocks=[[a, b, c, d]], symmetry=True,
                             order=5 if observable == "gap" else 4)
    if observable == "gap":
        calc.add_excitations()  # the lowest triplet of a plaquette
        band, = calc.run(threads=8).band_branches([[0, 0]])
        triplet, = band["branches"]
        series = triplet["energy"]
    else:
        # The field has opposite signs on the two sublattices, as in H' = h (Σ_A Sᶻ - Σ_B Sᶻ).
        calc.add_static_response(glc.spin("z", weights=[1, -1, 1, -1]))
        series = calc.run(threads=8).static_response().susceptibility.coefficients
    data[observable][ratio] = series

with open("result.json", "w") as f:
    json.dump(data, f)
