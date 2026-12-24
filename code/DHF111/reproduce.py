import json, glc
outputs = {}
"""Arlego and Brenig, Eq. (7). Spin-½ tube with straight and twisted links."""

rung = glc.block()
ring = [rung.add_spin(0.5, [0, y, z]) for y, z in [(0, 0), (1, 0), (1, 1), (0, 1)]]
edges = list(zip(ring, ring[1:]+ring[:1]))
for a, b in edges:
    rung.add_exchange(a, b, 1)

# Eight distinct slopes separate all seventh-degree monomials. Keep three checks.
samples = [(1, k/8) for k in (-8, -7, -4, -2, 2, 4, 7, 8)] + [(1, 0), (0, 1), (0.375, 0.625)]
data = []
for j1, j2 in samples:
    cell = glc.unit_cell([1, 0, 0], [0, 1, 0], [0, 0, 1], dimension=1)
    model = glc.model(cell)
    site = model.add_site(rung)
    for a, b in edges:
        model.add_exchange(site[a], site[a], [1], j1)
        model.add_exchange(site[a], site[b], [1], j2)  # One step around the next ring.
    calc = glc.local_product(model, order=7)
    r = calc.run(threads=1)
    data.append([j1, j2, r.energy_per_cell.coefficients])

# Table I gives the isolated ring spectrum shared by all the runs.
frame = r["local_frames"][0]
levels = list(zip(frame["levels"], frame["total_spin"], frame["magnetic_number"]))
outputs["base"] = dict(samples=data, levels=levels)

"""Four-spin tube, Eq. (A7) and Figs. 6–7. Two triplets on neighboring rings."""

cell = glc.unit_cell([1,0,0], [0,1,0], [0,0,1], dimension=1)
ring = [cell.add_site([0,y,z]) for y,z in [(0,0),(1,0),(1,1),(0,1)]]
data = []
# Five slopes separate the fourth-degree terms. Two more directions check the result.
for j1, j2 in [(1,-1), (1,-.5), (1,0), (1,.5), (1,1), (0,1), (1,.25), (.6,.4)]:
    model = glc.model(cell, spin=0.5)
    for i, a in enumerate(ring):
        b = ring[(i+1)%4]
        model.add_exchange(a, b, [0], 1)
        model.add_exchange(a, a, [1], j1)
        model.add_exchange(a, b, [1], j2)  # Twisted link.
    order = 6 if j1 == .6 else 4  # Figs. 6–7 use sixth order at (0.6, 0.4).
    calc = glc.local_product(model, blocks=[ring], order=order)
    calc.add_two_particle()  # The ring rotation separates the degenerate levels.
    r = calc.run(threads=1)
    data.append([j1, j2, r.to_dict()])

# Fig. 6 uses q = 99π/100. Compare two box radii and two continuum meshes.
spectra = [r.pair_spectrum([[.495]], cutoff=radius, mesh=mesh, order=n)[0]
           for n in (3,4,5,6) for radius,mesh in [(14,128),(18,256)]]

outputs["pair"] = dict(samples=data, spectra=spectra)

"""Four-spin tube at zero frustration, Eq. (10). Extract the one-triplet branch."""

cell = glc.unit_cell([1,0,0], [0,1,0], [0,0,1], dimension=1)
ring = [cell.add_site([0,y,z]) for y,z in [(0,0),(1,0),(1,1),(0,1)]]
model = glc.model(cell,spin=0.5)
for a,b in zip(ring,ring[1:]+ring[:1]):
    model.add_exchange(a,b,[0],1)
    model.add_exchange(a,a,[1],1)
calc = glc.local_product(model,blocks=[ring],order=6)
calc.add_two_particle()
outputs["gap"] = calc.run(threads=5).to_dict()

with open("result.json", "w") as f:
    json.dump(outputs, f, default=str, allow_nan=False)
