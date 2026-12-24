"""Singh and Young, square-lattice ±J transverse Ising spin glass at h_T = 1."""
import json
import glc

# One sign per plaquette of a 2 by 2 tile. Rotations and reflections give six classes.
# Negative plaquettes are frustrated. Signs repeat after two rows, link signs after four.
width, height = 10, 12
cell = glc.unit_cell([width, 0], [0, height])
sites = {(x, y): cell.add_site([x, y]) for x in range(width) for y in range(height)}
data = {}
for tile in ["++++", "-+++", "--++", "-++-", "---+", "----"]:
    model = glc.model(cell, spin=0.5, field=[0, 0, 2])  # Pauli z = 2 Sz, after rotating axes.
    for x in range(width):
        sign = 1
        for y in range(height):
            s = sites[x, y]
            dx, i = divmod(x+1, width)
            dy, j = divmod(y+1, height)
            model.add_exchange(s, sites[i, y], [dx, 0], [[-4*sign, 0, 0], [0, 0, 0], [0, 0, 0]])
            model.add_exchange(s, sites[x, j], [0, dy], [[-4, 0, 0], [0, 0, 0], [0, 0, 0]])
            if tile[2*(y % 2) + x % 2] == "-":
                sign = -sign  # The product of adjacent horizontal signs fixes the flux.

    # A common field on sites 0 and r measures 2 chi_00 + 2 chi_0r for r != 0.
    # The nearest image of the source cell is ten steps away. It cannot enter at order 8.
    data[tile] = {}
    for dx in range(-4, 5):
        for dy in range(-4, 5):
            distance = abs(dx) + abs(dy)
            if distance > 4:
                continue  # chi_0r starts at J^distance, so its square starts at J^(2 distance).
            weights = [0]*len(sites)
            weights[0] = weights[sites[dx % width, dy % height].index] = 1
            # The response cell requires more than the default cluster limit.
            calc = glc.ising(model, axes=[[0, 0, 1]]*len(sites), algorithm="sites",
                             order=8-distance, symmetry=True, limits=dict(max_clusters=4_000_000))
            calc.add_static_response(glc.spin([2, 0, 0], weights=weights))
            r = calc.run(threads=12)
            data[tile][f"{dx},{dy}"] = r.static_response(per="cell").susceptibility.coefficients

response = data
# Equal-time spin pairs on the 3 by 3 tile.
# The two strings give the horizontal and vertical bond signs in row-major order.
links = [("+++++++++", "+++++++++"), ("+++++++++", "++++++++-"),
         ("++++++++-", "++++++++-"), ("++++++++-", "+++++++-+"),
         ("+++++++--", "+++++++++"), ("+++++++--", "+++++++-+"),
         ("++++++---", "+++++++++"), ("+++++-+++", "+++++++-+"),
         ("+++++-+--", "+++++++-+"), ("+++++-+-+", "+++++++--"),
         ("+++++----", "+++++++++"), ("++++----+", "+++++++++"),
         ("++++---++", "++++++++-")]

cell = glc.unit_cell([3, 0], [0, 3])
sites = [cell.add_site([x, y]) for y in range(3) for x in range(3)]
data = {}
for horizontal, vertical in links:
    model = glc.model(cell, spin=0.5, field=[0, 0, 2])  # Rotate the transverse field onto z.
    for k, s in enumerate(sites):
        y, x = divmod(k, 3)
        for dx, dy, signs in [(1, 0, horizontal), (0, 1, vertical)]:
            a, i = divmod(x+dx, 3)
            b, j = divmod(y+dy, 3)
            xx = -4 if signs[k] == "+" else 4  # Pauli exchange in spin units.
            model.add_exchange(s, sites[3*j+i], [a, b], [[xx, 0, 0], [0, 0, 0], [0, 0, 0]])

    # Off-site correlations start at order one, so their squares reach degree ten.
    # The ninth-order inventory of translated clusters exceeds the 100,000 default.
    calc = glc.ising(model, axes=[[0, 0, 1]]*9, order=9, algorithm="sites",
                     symmetry=True, limits=dict(max_clusters=500_000))
    calc.add_static_structure_factor({"x": glc.spin([2, 0, 0])}, momenta=[])
    r = calc.run(threads=12)
    data[horizontal + vertical] = r["static_structure"]["covariance"]

data = [response,data]

with open("result.json", "w") as f:
    json.dump(data, f, allow_nan=False)
