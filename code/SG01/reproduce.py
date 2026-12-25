"""Singh and Young, Phys. Rev. E 96, 022139 (2017), arXiv:1707.01557, Eqs. (1)-(5).

Quantum Ising spin glass on the square lattice at zero temperature,
    H = -h_T Σ_i σˣ_i - Σ_<ij> J_ij σᶻ_i σᶻ_j,  J_ij = ±J with equal probability,
expanded in J/h_T with h_T = 1. The averages are even in J, so the paper uses x = (J/h_T)².
Here the spin axes are turned to put the field along z and the exchange along x.

The average over signs. Changing the axes of single spins moves the signs around but keeps
their product round each square. A square with product -1 is frustrated. Every average in
the paper depends only on which squares are frustrated, and these are independent.
The calculation repeats each pattern of frustrated squares with period L, which makes some
squares equal. That matters only for a connected graph that surrounds two equal squares, or for
L = 3 one that surrounds nine different ones, since an even number of the nine is frustrated. It
uses at least 10 bonds for L = 2 and 12 for L = 3, where a bond used twice counts twice.
So L = 2 is exact through x⁴ and L = 3 through x⁵.
"""
import json
import glc

J = [[-4, 0, 0], [0, 0, 0], [0, 0, 0]]  # -σˣσˣ in terms of S = σ/2
minus_J = [[4, 0, 0], [0, 0, 0], [0, 0, 0]]
data = {}

# 1. Static susceptibility χ_0r for the spin-glass susceptibility and the local moments,
# through x⁴. The keys give the squares (0,0), (1,0), (0,1), (1,1) of the L = 2 pattern,
# with "-" for frustrated. All other patterns follow by symmetry.
data["response"] = {}
# A field on sites 0 and r acts on their copies in every cell. These are at least 10 - |r| steps
# away, and the order below is 8 - |r|, too low to connect them.
# The horizontal signs below repeat after four rows, so the height is a multiple of four.
width, height = 10, 12
cell = glc.unit_cell([width, 0], [0, height])
sites = {(x, y): cell.add_site([x, y]) for x in range(width) for y in range(height)}
for pattern in ["++++", "-+++", "--++", "-++-", "---+", "----"]:
    model = glc.model(cell, spin=0.5, field=[0, 0, 2])
    for x in range(width):
        # Vertical bonds are all positive. The horizontal sign changes across a frustrated square.
        positive = True
        for y in range(height):
            shift_x, right = divmod(x + 1, width)
            shift_y, up = divmod(y + 1, height)
            model.add_exchange(sites[x, y], sites[right, y], [shift_x, 0], J if positive else minus_J)
            model.add_exchange(sites[x, y], sites[x, up], [0, shift_y], J)
            if pattern[2*(y % 2) + x % 2] == "-":
                positive = not positive

    # The response to a field on sites 0 and r together is χ_00 + χ_rr + 2χ_0r.
    # χ_0r starts at order |r| in J, so its square through J⁸ needs order 8 - |r|.
    responses = []
    for dx in range(-4, 5):
        for dy in range(-4, 5):
            distance = abs(dx) + abs(dy)
            if distance > 4:
                continue
            # The large cell has more clusters than the default limit of 100,000.
            calc = glc.ising(model, axes=[[0, 0, 1]]*len(sites), order=8 - distance, algorithm="sites",
                             symmetry=True, limits={"max_clusters": 4_000_000})
            r = (dx % width, dy % height)
            field = [1 if site in ((0, 0), r) else 0 for site in sites]
            calc.add_static_response(glc.spin([2, 0, 0], weights=field))
            chi = calc.run(threads=8).static_response(per="cell").susceptibility
            responses.append([dx, dy, chi.coefficients])
    data["response"][pattern] = responses

# 2. Equal-time correlations <σˣ_i σˣ_j> for S(0), through x⁵. One choice of bond signs for
# each class of L = 3 patterns: horizontal, then vertical bonds, row by row.
bond_signs = [("+++++++++", "+++++++++"), ("+++++++++", "++++++++-"),
              ("++++++++-", "++++++++-"), ("++++++++-", "+++++++-+"),
              ("+++++++--", "+++++++++"), ("+++++++--", "+++++++-+"),
              ("++++++---", "+++++++++"), ("+++++-+++", "+++++++-+"),
              ("+++++-+--", "+++++++-+"), ("+++++-+-+", "+++++++--"),
              ("+++++----", "+++++++++"), ("++++----+", "+++++++++"),
              ("++++---++", "++++++++-")]
data["pairs"] = []
cell = glc.unit_cell([3, 0], [0, 3])
sites = [cell.add_site([x, y]) for y in range(3) for x in range(3)]
for horizontal, vertical in bond_signs:
    model = glc.model(cell, spin=0.5, field=[0, 0, 2])
    for k, site in enumerate(sites):
        y, x = divmod(k, 3)
        shift_x, right = divmod(x + 1, 3)
        shift_y, up = divmod(y + 1, 3)
        model.add_exchange(site, sites[3*y + right], [shift_x, 0], J if horizontal[k] == "+" else minus_J)
        model.add_exchange(site, sites[3*up + x], [0, shift_y], J if vertical[k] == "+" else minus_J)

    # The correlation of different sites starts at order one, so its square through J¹⁰
    # needs order nine. The number of clusters is above the default limit of 100,000.
    calc = glc.ising(model, axes=[[0, 0, 1]]*9, order=9, algorithm="sites",
                     symmetry=True, limits={"max_clusters": 500_000})
    calc.add_static_structure_factor({"x": glc.spin([2, 0, 0])})
    pairs = calc.run(threads=8)["static_structure"]["covariance"]
    data["pairs"].append([horizontal, vertical, [[re for re, im in pair["coefficients"]] for pair in pairs]])

with open("result.json", "w") as f:
    json.dump(data, f)
