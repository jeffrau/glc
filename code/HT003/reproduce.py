"""Seifert and Drumheller, Phys. Rev. B 18, 3703 (1978). Dzyaloshinsky-Moriya exchange.

    H = -2 Σ_<ij> [J S_i·S_j + D·(S_i × S_j)],  J = 1, D along z,
on the square lattice. Reversing a bond reverses the sign of its second term, so each
bond carries an arrow from i to j. Table I has ten patterns of arrows.
High-temperature series for the heat capacity and for the susceptibility parallel (z) and
perpendicular (x) to D.
"""
import json
import glc

# The arrows of Table I, row by row: horizontal bonds, the vertical bonds below them,
# the next horizontal bonds and the vertical bonds below those. The pattern then repeats.
patterns = {
    1: "→← ↓↑ ←→ ↑↓",
    2: "→← ↓↑ ←→ ↓↑",
    3: "→→ ↓↑ ←← ↓↑",
    4: "←→ ↓↑ →← ↑↓",
    5: "→← ↓↑ →← ↑↓",
    6: "→← ↓↑ →← ↓↑",
    7: "→→ ↓↑ →→ ↓↑",
    8: "→← ↓↓ →← ↑↑",
    9: "→← ↓↓ →← ↓↓",
    10: "→→ ↓↓ →→ ↓↓",
}
cell = glc.unit_cell([2, 0], [0, 2])
site = {(x, y): cell.add_site([x, y]) for y in (0, 1) for x in (0, 1)}  # y points down

data = {}
for S in [0.5, 1, 1.5]:
    for pattern, arrows in patterns.items():
        row1, below1, row2, below2 = arrows.split()
        right = dict(zip(site, row1 + row2))     # the bond to the right of each site
        down = dict(zip(site, below1 + below2))  # the bond below each site
        # Complex conjugation turns D into -D, so every coefficient is even in D.
        # Through β⁵ it stops at D⁴ and three values of D fix it.
        for D in [0, 1, 2]:
            model = glc.model(cell, spin=S)
            for (x, y), i in site.items():
                for arrow, j, shift in [(right[x, y], site[1-x, y], [x, 0]),
                                        (down[x, y], site[x, 1-y], [0, y])]:
                    d = D if arrow in "→↓" else -D
                    model.add_exchange(cell.bond(i, j, shift),
                                       [[-2, -2*d, 0], [2*d, -2, 0], [0, 0, -2]])
            # C through β⁵ and χ through β⁴.
            calc = glc.high_temperature(model, order=5, symmetry=True)
            calc.add_observable("Sz", glc.spin("z"))
            calc.add_observable("Sx", glc.spin("x"))
            result = calc.run()
            data[f"{S}_{pattern}_{D}"] = {"C": result.heat_capacity().coefficients,
                                          "z": result.susceptibility("Sz").coefficients,
                                          "x": result.susceptibility("Sx").coefficients}

with open("result.json", "w") as f:
    json.dump(data, f)
