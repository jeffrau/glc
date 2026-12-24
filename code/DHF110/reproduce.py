"""Piekarewicz and Shepard, two ways to expand the spin-half Heisenberg ladder."""
import json
import glc

data = {}
for basis, size, order in [("rung", 1, 7), ("plaquette", 2, 4)]:
    cell = glc.unit_cell([size, 0, 0], [0, 1, 0], [0, 0, 1], dimension=1, coordinates="fractional")
    block = glc.block()
    legs = [[block.add_spin(.5, [i/size, y, 0]) for i in range(size)] for y in (0, 1)]
    for a, b in zip(*legs):
        block.add_exchange(a, b, 1)
    if size == 2:
        for left, right in legs:
            block.add_exchange(left, right, 1)

    # Only the links between these singlet blocks carry λ.
    model = glc.model(cell)
    site = model.add_site(block)
    for leg in legs:
        model.add_exchange(site[leg[-1]], site[leg[0]], [1], 1)
    calc = glc.local_product(model, order=order)
    calc.add_excitations()
    r = calc.run(threads=1)
    # Eq. (20) uses the momentum of the block. The gap is at π or 0 respectively.
    bands = r.band_branches([[0.5 if size == 1 else 0]])
    hops = [[a, b, d[0], [z.real for z in h]] for (a, b, d), h in r.hopping.items()]
    data[basis] = dict(energy=r.energy_per_cell.coefficients, bands=bands, hopping=hops)

    if basis == "plaquette":  # Table II goes further for the ground state alone.
        ground = glc.local_product(model, order=11)
        data["energy"] = ground.run(threads=1).energy_per_cell.coefficients

with open("result.json", "w") as f:
    json.dump(data, f, allow_nan=False)
