"""Dusuel, Schmidt and Vidal, Phys. Rev. Lett. 100, 177204 (2008). The Kitaev honeycomb model,

    H = -Σ_α J_α Σ_<ij>_α σᵅ_i σᵅ_j,  α = x, y, z, Eq. (1),
with Jz = 1/2, expanded in Jx and Jy about isolated z links (dimers).

For a fixed set of vortices the model reduces to one particle hopping on the honeycomb
lattice, with amplitude ±2J_α on each link. The signs set the vortices, and the ground
state fills every negative level. The particle is represented here by one flipped spin in
an XY magnet. Dimers sit at i n1 + j n2, and the x and y links join dimers separated by
n1 and n2. A σᶻ or σʸσˣ acting on a dimer reverses the sign of two of its links.
"""
import json
import glc

def hopping(t):
    """XY exchange that moves a flipped spin with amplitude t."""
    return [[2*t, 0, 0], [0, 2*t, 0], [0, 0, 0]]

def projector(patch, Jy, flipped_x, flipped_y, order):
    """Series of the projector onto the negative levels, between the sites of an open patch.

    Jx = λ and Jy = 0 or λ or λ/2. The lists give the dimers r at which the x link from
    r - n1 and the y link from r - n2 have a reversed sign.
    """
    cell = glc.unit_cell([40, 0], [0, 40])  # The patch does not touch its images.
    dimers = {r: (cell.add_site(r), cell.add_site([r[0] + 0.25, r[1]])) for r in patch}
    model = glc.model(cell, spin=0.5, field=[0, 0, 6])  # No flipped spin is the ground state.
    strong = []
    for (i, j), (a, b) in dimers.items():
        strong.append(model.add_exchange(a, b, [0, 0], hopping(1)))
        for to, J, flipped in [((i+1, j), 1, flipped_x), ((i, j+1), Jy, flipped_y)]:
            if to in dimers:
                sign = -1 if to in flipped else 1
                model.add_exchange(a, dimers[to][1], [0, 0], hopping(2*sign*J))
    calc = glc.local_product(model, blocks=list(dimers.values()), strong=strong, order=order)
    calc.add_excitations(momenta=[[0, 0]], evaluate_at=0)
    calc.add_dynamical_structure_factor(
        {str(i): glc.spin([2, 0, 0], site=site) for i, site in enumerate(cell.sites)})
    # Sum over the lower levels k of <0|2Sˣ_i|k><k|2Sˣ_j|0>, normalized per spin.
    tensor = calc.run(threads=8).spectrum([[0, 0]], at=0)[0]["total_tensor_series"]
    return [[[len(cell.sites)*re for re, _ in row] for row in matrix] for matrix in tensor]

data = {}

# 1. Dimer (0, 0) and its surroundings. Through order six a particle goes at most three
# dimers away and back. The projectors with and without vortices differ from order one,
# so order five gives their squared difference through order six.
patch = [(i, j) for i in range(-3, 4) for j in range(-3, 4) if abs(i) + abs(j) <= 3]
sectors = {  # dimers with a reversed x link, and with a reversed y link
    "free": ([], []),                       # no vortices
    "full": ([r for r in patch if r[1] % 2], []),  # a vortex in every plaquette
    "z": ([(0, 0)], [(0, 0)]),              # after σᶻ, vortices left and right of the dimer
    "y": ([(0, 0)], [(0, 1)]),              # after σʸσˣ, vortices above and below it
}
for name, flipped in sectors.items():
    for Jy in [0, 1]:
        data[f"{name}, Jy {Jy}"] = projector(patch, Jy, *flipped, order=5)

# 2. Strings of m operators σᶻ on neighbouring dimers in a horizontal row, Eq. (17). The
# second-order probability needs only the links that change and the projectors to order one.
for m in [1, 2, 3, 4, 25]:
    string = [(k, -k) for k in range(m)]
    patch = sorted({(k-di, -k-dj) for k in range(m) for di, dj in [(0, 0), (1, 0), (0, 1)]})
    for Jy in [1, 0.5]:
        data[f"string {m}, Jy {Jy}"] = [projector(patch, Jy, *flipped, order=1)
                                        for flipped in [([], []), (string, string)]]

with open("result.json", "w") as f:
    json.dump(data, f)
