"""Fifth-order triplon spectrum of a square plaquette, Fig. 2."""
import json
import glc

cell = glc.unit_cell([2, 0, 0], [0, 2, 0], [0, 0, 3], dimension=2)
sites = [cell.add_site(r) for r in ([0, 0], [0, 1], [1, 1], [1, 0])]
data = {}
# The two additional fourth-order models omit only internal diagonals as a diagnostic.
for b, c, n, omit in [(.15, .76, 5, False), (.2, .12, 5, False),
                      (.3, .05, 4, False), (0, .39, 4, False),
                      (.2, .12, 4, True), (.3, .05, 4, True)]:
    model = glc.model(cell, spin=0.5)
    perimeter = []
    for bond in glc.neighbours(cell):
        edge = model.add_exchange(bond, 1)
        if not any(bond.shift):
            perimeter.append(edge)
    diagonals = glc.neighbours(cell, shell=2)
    if omit:
        diagonals = [bond for bond in diagonals if any(bond.shift)]
    model.add_exchange(diagonals, b)
    model.add_exchange(glc.neighbours(cell, shell=3), c)
    # Only the perimeter belongs to H₀. Both internal diagonals scale with J1.
    calc = glc.local_product(model, blocks=[sites], strong=perimeter, order=n,
                             symmetry=True, wave_storage="sparse")
    calc.add_excitations()
    data["cut"+str(b) if omit else str(b)] = calc.run(threads=12 if n == 5 else 6).to_dict()

with open("result.json", "w") as f:
    json.dump(data, f, allow_nan=False)
