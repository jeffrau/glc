"""Néel expansion for nearest-neighbour spin-half antiferromagnets, Jz = 1."""
import json
import math
import glc

data = {}
# Orders for the band, static yy and zz pairs, and exclusive yy pole respectively.
for lattice, dim, orders in [("square", 2, (12, 12, 12, 10)), ("cubic", 3, (10, 9, 10, 8))]:
    cell = glc.unit_cell([1, 0], [0, 1]) if dim == 2 else glc.unit_cell([1, 0, 0], [0, 1, 0], [0, 0, 1])
    cell.add_site([0]*dim)
    model = glc.model(cell, spin=0.5)
    # A π rotation about y on sublattice B aligns the Néel axes and leaves Sy unchanged.
    model.add_exchange(glc.neighbours(cell), [[-1, 0, 0], [0, 1, 0], [0, 0, -1]])
    # The longer series exceed 100,000 clusters, including the pole by order nine.
    options = dict(axes=[[0, 0, 1]], algorithm="sites", symmetry=True, limits={"max_clusters": 4000000})
    q = [0.5]*dim + [0]*(3-dim)
    momenta = [q, [0.5, 0, 0], [v/2 for v in q]]
    calc = glc.ising(model, order=orders[0], arithmetic="rational", **options)
    calc.add_excitations()
    r = calc.run(threads=4)
    branch, = r.branches([0, 0, 0], direction=[1/math.tau, 0, 0])
    block = {"bands": [r.band_series(k).coefficients_text for k in momenta],
             "curvature": branch.curvature.coefficients}

    for axis, n in zip(("y", "z"), orders[1:3]):
        calc = glc.ising(model, order=n, **options)
        calc.add_static_structure_factor({axis: glc.spin(axis)})
        r = calc.run(threads=4)
        # Sz changes sign on B. Shift its momentum by the ordering vector.
        ks = [k[:dim] for k in momenta] + [[0]*dim]
        if axis == "z":
            ks = [[v-0.5 for v in k] for k in ks]
        block[axis] = {"values": [r.variance(axis, momentum=k).coefficients for k in ks],
                       "pairs": [[d, [z.real for z in row]] for d, row in r.connected_correlations(axis, axis).items()]}

    # A line of 24 points about Q resolves the quadratic term through tenth order.
    line = [[0.5+i/24, *q[1:]] for i in range(24)] + momenta[1:]
    calc = glc.ising(model, order=orders[3], **options)
    calc.add_excitations(momenta=line)
    calc.add_dynamical_structure_factor({"y": glc.spin("y")})
    r = calc.run(threads=4)
    block["pole"] = [[2*v for v in r.one_particle_weight("y", momentum=k).coefficients] for k in line]
    data[lattice] = block

with open("result.json", "w") as f:
    json.dump(data, f, indent=2, allow_nan=False)
