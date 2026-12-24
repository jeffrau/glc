import json, glc
outputs = {}

import math

cell = glc.unit_cell([1])
a, b = cell.add_site([0]), cell.add_site([0])

def chain(y):
    model = glc.model(cell, spin=0.5)
    model.add_exchange(a, b, [0], 1)  # The strong dimer sets the energy unit.
    model.add_exchange(b, a, [1], 1)  # Weak bond λ.
    if y:
        for site in (a, b):
            model.add_exchange(site, site, [1], y)  # Second neighbour yλ.
    return model

alternating = chain(0)
disorder = chain(0.5)  # Both second-neighbor bonds have strength λ/2.
data = {}

# Tables I and II. Use sparse wave amplitudes at order nine.
limits = dict(max_local_workspace_bytes=16 * 1024**3)
for name, model in (("alternating", alternating), ("disorder", disorder)):
    calc = glc.local_product(model, blocks=[[a, b]], order=9, wave_storage="sparse", limits=limits)
    calc.add_two_particle()
    result = calc.run(threads=3)

    # A cell spans two spins. At k = π/2 (q = 1/2), branches 1 and 2
    # have odd and even separation. At k = 0 allow both separations.
    sectors = [(0.5, "odd"), (0.5, "even")]
    if name == "disorder":
        sectors.append((0, None))
    levels, bands = [], []
    for radius, mesh in ((72, 64), (96, 96)):  # Check pair tails and continuum resolution.
        bands.append(result.band_branches([[j/mesh] for j in range(mesh)]))
        for q, parity in sectors:
            # The even states on the alternating chain have longer tails.
            cutoff = 2*radius if parity == "even" and name == "alternating" else radius
            for exchange in ("symmetric", "antisymmetric"):  # S,Q versus T.
                point, = result.pair_bound_series([[q]], cutoff=cutoff, mesh=mesh,
                                                  relative_parity=parity, flavor_exchange=exchange)
                levels.append(point)
    data[name] = dict(levels=levels, bands=bands)

# Eq. (11) has four harmonics. A fifth point tests the interpolation.
calc = glc.local_product(alternating, blocks=[[a, b]], order=3)
calc.add_two_particle()
result = calc.run(threads=3)
# Repeat at 88 and 100 cells with different samples to test the fitted harmonics.
grids = [(88, [-1, -0.9375, -0.8125, -0.75, -0.875]),
         (100, [-0.984375, -0.90625, -0.796875, -0.71875, -0.96875])]
samples = []
for radius, cosines in grids:
    points = [[math.acos(x) / math.tau] for x in cosines]  # q in reciprocal cells.
    # Keep the continuum mesh at 64 while varying the separation cutoff.
    levels = {name: result.pair_bound_series(points, cutoff=radius, mesh=64, flavor_exchange=sign)
              for name, sign in (("T1", "antisymmetric"), ("Q1", "symmetric"))}
    samples.append(dict(cosines=cosines, levels=levels))
data["dispersion"] = samples

outputs["base"] = data

cell = glc.unit_cell([1])
a, b = cell.add_site([0]), cell.add_site([0])
model = glc.model(cell, spin=0.5)
model.add_exchange(a, b, [0], 1)
model.add_exchange(b, a, [1], 1)
for site in (a, b):
    model.add_exchange(site, site, [1], 0.5)

# The free continuum uses one-triplet energies. Sparse waves keep order 19 manageable.
calc = glc.local_product(model, blocks=[[a, b]], order=19, wave_storage="sparse")
calc.add_excitations()
data = calc.run(threads=3).to_dict()

outputs["continuum"] = data

with open("result.json", "w") as f:
    json.dump(outputs, f, default=str, allow_nan=False)
