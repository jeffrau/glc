"""Four-leg spin tube. Approach each plaquette crossing from both sides."""
import json
import glc

plaquette = glc.block()
ring = [plaquette.add_spin(0.5, [0]) for _ in range(4)]
edges = list(zip(ring, ring[1:] + ring[:1]))
for a, b in edges:
    plaquette.add_exchange(a, b, 1)

data = []
for j1, j2 in [(1, 0), (0, 1), (1, 1), (0.5, 0.25)]:
    for h in (0.75, 1.25, 1.75, 2.25):  # Isolate the lowest particle or hole at each crossing.
        model = glc.model(field=[0, 0, h])
        site = model.add_site(plaquette)
        for a, b in edges:
            model.add_exchange(site[a], site[a], [1], j1)  # Straight
            model.add_exchange(site[a], site[b], [1], j2)  # Twisted by one site
        calc = glc.local_product(model, order=2)
        calc.add_excitations()
        result = calc.run(threads=1)
        data.append(
            [j1, j2, h, result.energy_per_cell.coefficients, result.band_branches([[0], [0.25], [0.5]])]
        )

with open("result.json", "w") as f:
    json.dump(data, f, allow_nan=False)
