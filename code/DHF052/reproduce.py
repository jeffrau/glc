import json, glc
outputs = {}
"""Collins and Hamer, Table I. One-triplet and total transverse weights."""


q = [[0.5, 0.5], [0, 0]]  # In-plane (π,π) and (0,0) in reciprocal cells.
points = [k + [1] for k in q]


def bilayer(order, *, full=False, **options):
    # Half a cell between layers gives a minus sign at qz = 1. The x control uses no offsets.
    cell = glc.unit_cell([1, 0, 0], [0, 1, 0], [0, 0, 1 if full else 2],
                         dimension=2, coordinates="fractional")
    z = 0 if full else 0.25
    a, b = cell.add_site([0, 0, -z]), cell.add_site([0, 0, z])
    model = glc.model(cell, spin=0.5)
    model.add_exchange(a, b, [0, 0], 1)
    for shift in ([1, 0], [0, 1]):
        for site in (a, b):
            model.add_exchange(site, site, shift, 1)
    # Retain the rung centre as the origin of both Fourier amplitudes.
    return glc.local_product(model, blocks=[[a, b]], block_origins=[[0, 0, 0]], order=order, **options)


calc = bilayer(8, symmetry=True, limits=dict(max_clusters=3000000, worker_batch_size=256))
calc.add_excitations(momenta=points)
calc.add_dynamical_structure_factor({"odd":glc.spin("z")})
calc.add_static_structure_factor({"odd":glc.spin("z")}, momenta=points)
r = calc.run(threads=5)
outputs["base"] = r['series']
calc = bilayer(6, symmetry=True, limits=dict(max_clusters=3000000, worker_batch_size=256))
calc.add_two_particle()
r = calc.run(threads=4)

# Compare bound levels to the lower continuum edge at Γ + M, and
# the antibound level to the upper edge at the diagonal midpoint.
bands = r.band_branches([[0,0],[.5,.5],[.25,.25],[.5,0]])
levels = []
for symmetry in ["symmetric","antisymmetric"]:
    item, = r.pair_bound_series([[.5,.5]], cutoff=4, mesh=16, max_dimension=3500, flavor_exchange=symmetry)
    assert item["status"] == "resolved"
    shell, = item["shells"]
    for p in shell["poles"]:
        levels.append([p["multiplicity"], p["energy"], p["cutoff_error"], p["leakage"]])
outputs["binding"] = [bands, levels]

with open("result.json", "w") as f:
    json.dump(outputs, f, default=str, allow_nan=False)
