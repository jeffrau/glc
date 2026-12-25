"""Schmidt, Dusuel and Vidal, Phys. Rev. Lett. 100, 057208 (2008). The Kitaev honeycomb model,

    H = -Σ_α J_α Σ_<ij>_α σᵅ_i σᵅ_j,  α = x, y, z, Eq. (1),
with Jz = 1/2, expanded in Jx and Jy about isolated z links (dimers).

For a fixed set of vortices the model reduces to one particle hopping on the honeycomb
lattice, with amplitude ±2J_α on each link. The signs set the vortices, and the ground
state fills every negative level. The particle is represented here by one flipped spin in
an XY magnet. Dimers sit at i n1 + j n2, and the x and y links join dimers separated by
n1 and n2.
"""
import json
import glc

def hopping(t):
    """XY exchange that moves a flipped spin with amplitude t."""
    return [[2*t, 0, 0], [0, 2*t, 0], [0, 0, 0]]

data = {}

# 1. Uniform and striped vortices, Eqs. (11)-(13) and (15). An isolated dimer has levels
# ±2Jz = ±1. A field raises both by 5, so that no flip is the ground state. The hopping of
# the lowest excitation is then the Hamiltonian of the negative levels, plus 5 on the diagonal.
patterns = {               # sign of the x links in each row of the cell, and its shift
    "free": ([1], 0),            # no vortices
    "full": ([1, -1], 0),        # a vortex in every plaquette
    "rows": ([1, 1, -1, -1], 1),   # vortices in every second horizontal row
    "bands": ([1, 1, -1, -1], 0),  # vortices in every second diagonal band
}
for name, (signs, shift) in patterns.items():
    rows = len(signs)
    for Jy in [1, 0.5]:  # Jx = λ and Jy = λ or λ/2
        cell = glc.unit_cell([1, -shift], [0, rows])
        dimers = [(cell.add_site([0, j]), cell.add_site([0.25, j])) for j in range(rows)]
        model = glc.model(cell, spin=0.5, field=[0, 0, 5])
        strong = []
        for j, (a, b) in enumerate(dimers):
            strong.append(model.add_exchange(a, b, [0, 0], hopping(1)))
            # n1 leads to row j + shift of the next cell, and n2 to row j + 1. With the
            # negative sign the gap without vortices is at zero momentum, as in Eq. (15).
            to, _ = dimers[(j + shift) % rows]
            model.add_exchange(b, to, [1, (j + shift)//rows], hopping(-2*signs[j]))
            to, _ = dimers[(j + 1) % rows]
            model.add_exchange(b, to, [0, (j + 1)//rows], hopping(-2*Jy))
        calc = glc.local_product(model, blocks=dimers, strong=strong, order=6)
        calc.add_excitations()
        hops = calc.run().hopping
        data[f"{name}, Jy {Jy}"] = [[c.real for c in hops[j, j, (0, 0, 0)]] for j in range(rows)]
        if name == "free" and Jy == 1:
            data["band"] = {f"{x},{y}": [c.real for c in series]
                            for (_, _, (x, y, _)), series in hops.items()}

# 2. One and two vortices, Fig. 2, with Jx = Jy = λ, in a cell of 4 by 4 dimers. Through
# order eight vortices interact at most two plaquettes apart, so the cells are independent.
# Reversing the signs of the links that a string crosses puts vortices at its two ends. The
# lists give the dimers at which these x and y links start.
strings = {
    "vacuum": ([], []),
    "far": ([(2, 1), (2, 2)], [(1, 0), (2, 0)]),  # two vortices too far apart to interact
    "edge": ([], [(1, 0)]),                       # plaquettes that share a link
    "vertical": ([(1, 1)], [(1, 0)]),             # one above the other
    "horizontal": ([(1, 0)], [(1, 0)]),           # side by side
}
for name, (x_links, y_links) in strings.items():
    cell = glc.unit_cell([4, 0], [0, 4])
    dimers = {(i, j): (cell.add_site([i, j]), cell.add_site([i + 0.25, j]))
              for i in range(4) for j in range(4)}
    model = glc.model(cell, spin=0.5, field=[0, 0, 4])
    strong = []
    for (i, j), (a, b) in dimers.items():
        strong.append(model.add_exchange(a, b, [0, 0], hopping(1)))
        next_cell, k = divmod(i + 1, 4)
        model.add_exchange(b, dimers[k, j][0], [next_cell, 0],
                           hopping(-2 if (i, j) in x_links else 2))
        next_cell, k = divmod(j + 1, 4)
        model.add_exchange(b, dimers[i, k][0], [0, next_cell],
                           hopping(-2 if (i, j) in y_links else 2))
    # Sixteen dimers in the cell need more than the default 100,000 clusters.
    calc = glc.local_product(model, blocks=list(dimers.values()), strong=strong, order=8,
                             limits={"max_clusters": 250_000})
    calc.add_excitations()
    hops = calc.run(threads=8).hopping
    data[name] = [[c.real for c in hops[i, i, (0, 0, 0)]] for i in range(16)]

# 3. The correlation <σᶻσᶻ> on dimer (0, 0), Fig. 5, with Jx = Jy = λ. It follows from the
# projector onto the negative levels. Through order four a particle goes at most two dimers
# away and back, so an open patch is enough.
patch = [(i, j) for i in range(-2, 3) for j in range(-2, 3) if abs(i) + abs(j) <= 2]
sectors = {  # dimers r at which the x link from r - n1 and the y link from r - n2 are reversed
    "no vortices": ([], []),
    "left and right": ([(0, 0)], [(0, 0)]),  # vortices left and right of the dimer
    "up and down": ([(0, 0)], [(0, 1)]),     # vortices above and below it
}
for name, (flipped_x, flipped_y) in sectors.items():
    cell = glc.unit_cell([20, 0], [0, 20])  # The patch does not touch its images.
    dimers = {r: (cell.add_site(r), cell.add_site([r[0] + 0.25, r[1]])) for r in patch}
    model = glc.model(cell, spin=0.5, field=[0, 0, 6])
    strong = []
    for (i, j), (a, b) in dimers.items():
        strong.append(model.add_exchange(a, b, [0, 0], hopping(1)))
        for to, flipped in [((i+1, j), flipped_x), ((i, j+1), flipped_y)]:
            if to in dimers:
                model.add_exchange(a, dimers[to][1], [0, 0], hopping(-2 if to in flipped else 2))
    calc = glc.local_product(model, blocks=list(dimers.values()), strong=strong, order=4)
    calc.add_excitations(momenta=[[0, 0]], evaluate_at=0)
    a, b = dimers[0, 0]
    calc.add_dynamical_structure_factor({"a": glc.spin([2, 0, 0], site=a),
                                         "b": glc.spin([2, 0, 0], site=b)})
    # Sum over the lower levels k of <0|2Sˣ_a|k><k|2Sˣ_b|0>, normalized per spin.
    tensor = calc.run().spectrum([[0, 0]], at=0)[0]["total_tensor_series"]
    data[name] = [len(cell.sites)*matrix[0][1][0] for matrix in tensor]

with open("result.json", "w") as f:
    json.dump(data, f)
