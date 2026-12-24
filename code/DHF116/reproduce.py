"""Joshi et al., Eqs. (2)–(3), (93)–(94). Hypercubic lattices of spin dimers."""
import json
import glc

results = {}
for d in (1, 2, 3):
    axes = [[int(i == j) for j in range(d)] for i in range(d)]
    dimer = glc.block()
    a = dimer.add_spin(0.5, [0]*d)
    b = dimer.add_spin(0.5, [.25]*d)
    dimer.add_exchange(a, b, 1)

    for kappa in (0, .5, .75, 1):  # Use .75 to check the interpolation in layer imbalance.
        model = glc.model(glc.unit_cell(*axes))
        site = model.add_site(dimer)
        for bond in glc.neighbours(model.cell):
            step = bond.reversed().shift  # Positive coordinate direction.
            model.add_exchange(site[a], site[a], step, 1+kappa)
            model.add_exchange(site[b], site[b], step, 1-kappa)

        ground = glc.local_product(model, order=7)
        energy = ground.run(threads=1).energy_per_cell  # One dimer per cell.
        bands = glc.local_product(model, order=5)
        bands.add_excitations()
        r = bands.run(threads=1)
        results[f"{d}D kappa={kappa}"] = dict(energy=energy.coefficients,
            hopping=r.to_dict()["hopping"], af=r.branches([.5]*d))

with open("result.json", "w") as f:
    json.dump(results, f, allow_nan=False)
