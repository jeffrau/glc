"""Phase diagram of the bcc S=1/2 Heisenberg antiferromagnet with first and second neighbor exchange"""
import json

import glc

# The interpolation grid uses six workers per coupling.
data = {}
# AF1 alternates between simple cubic sublattices. AF2 alternates within
# each sublattice, requiring a doubled cell.
for phase, weights in [("af1", [1, -1]), ("af2", [1, 1, -1, -1])]:
    if phase == "af1":
        cell = glc.unit_cell([1, 0, 0], [0, 1, 0], [0, 0, 1])
        positions = [[0, 0, 0], [0.5, 0.5, 0.5]]
    else:
        cell = glc.unit_cell([1, 1, 0], [1, -1, 0], [1, 0, 1], coordinates="fractional")
        positions = [[0, 0, 0], [0.25, -0.25, 0.5], [0.5, 0.5, 0], [0.75, 0.25, 0.5]]
    sites = [cell.add_site(x) for x in positions]
    probe = glc.spin("z", weights=weights)
    first, second = glc.neighbours(cell), glc.neighbours(cell, shell=2)
    nodes = [0, 1, -1, 0.5, -0.5, 0.875, -0.875]
    grid = [(str(i), 1, j, 8) for i, j in enumerate(nodes)]
    grid += [("j1", 1, 0, 10), ("j2", 0, 1, 12 if phase == "af1" else 11)]
    for key, j1, j2, order in grid:
        model = glc.model(cell, spin=0.5)
        model.add_exchange(first, j1)
        model.add_exchange(second, j2)
        # The order-12 endpoint needs the largest cluster budget. Cache repeated kernels.
        limits = dict(max_clusters=16_000_000 if order == 12 else 6_000_000,
                      kernel_cache_bytes=1024**3)
        calc = glc.high_temperature(model, order=order, symmetry=True, limits=limits)
        calc.add_observable("spin", probe)
        data[f"grid_{phase}_{key}"] = calc.run(threads=6).to_dict()

    # Recheck two ratios in the original cell labelling without symmetry.
    control = glc.unit_cell([1, 0, 0], [0, 1, 0], [0, 0, 1])
    basis = [control.add_site(x if phase == "af1" else [0, 0, 0]) for x in positions]
    for j in (0.5, 1):
        model = glc.model(control, spin=0.5)
        for shell, ratio in [(first, 1), (second, j)]:
            for bond in shell:
                model.add_exchange(basis[bond.a.index], basis[bond.b.index], bond.shift, ratio)
        # A smaller allowance suffices for the sixth-order control.
        calc = glc.high_temperature(model, order=6, limits=dict(max_clusters=1_500_000))
        calc.add_observable("spin", probe)
        data[f"bcc_{phase}_{j}"] = calc.run().to_dict()

with open("result.json", "w") as f:
    json.dump(data, f, allow_nan=False)
