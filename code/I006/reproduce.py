"""Local spin correlations in Heisenberg antiferromagnets"""
import json

import glc

data = {}
# One measured pair per two physical sites. Cl uses 4 Sz Sz, Ct uses 2 (Sx Sx + Sy Sy).
probes = {
    "Cl": [[0, 0, 0], [0, 0, 0], [0, 0, 8]],
    "Ct": [[4, 0, 0], [0, 4, 0], [0, 0, 0]],
}
axes = [[0, 0, 1], [0, 0, -1]]  # Opposite Néel sublattices.
staggered = glc.spin("z", weights=[1, -1])
for lattice, dim, top, orders in [
    ("sc", 3, 12, [6, 8, 7, 6]),
    ("square", 2, 14, [8, 8, 8, 6]),
]:
    cell = glc.unit_cell([1, 1, 0], [1, -1, 0], [dim-2, 0, 1],
                         dimension=dim, coordinates="fractional")
    a, b = cell.add_site([0, 0, 0]), cell.add_site([0.5, 0.5, 0])
    model = glc.model(cell, spin=0.5)
    model.add_exchange(glc.neighbours(cell), 1)

    # Allow the larger graph set and repeated kernels at high orders and long separations.
    limits = dict(max_clusters=25_000_000, kernel_cache_bytes=2 * 1024**3)
    calc = glc.ising(model, order=top, axes=axes, algorithm="sites", symmetry=True, limits=limits)
    calc.add_observable("spin", staggered)
    data[f"nearest_{lattice}"] = calc.run().to_dict()

    # The zero exchange marks the measured pair without changing the Hamiltonian.
    pairs = [("11", a, [1, 0]), ("20", a, [1, 1]), ("30", b, [1, 1]), ("40", a, [2, 2])]
    for (r, target, shift), order in zip(pairs, orders):
        model = glc.model(cell, spin=0.5)
        model.add_exchange(glc.neighbours(cell), 1)
        pair = cell.bond(a, target, shift + [0])
        model.add_exchange(pair, 0)
        for component, tensor in probes.items():
            calc = glc.ising(model, order=order, axes=axes, algorithm="sites",
                             symmetry=True, limits=limits)
            calc.add_observable("correlation", glc.bond_operator([pair], tensor))
            data[f"corr_{lattice}_{r}_{component}"] = calc.run().to_dict()

# On the chain, two cell translations separate spins by four lattice spacings.
cell = glc.unit_cell([1, 0, 0], [0, 2, 0], [0, 0, 3], dimension=1, coordinates="fractional")
a, b = [cell.add_site(x) for x in [[0], [0.5]]]
for name, order, direction in [('chain_r4_Cl', 22, "z"), ('chain_r4_Ct', 20, "x")]:
    model = glc.model(cell, spin=0.5)
    model.add_exchange(glc.neighbours(cell), 1)
    axes = [[0, 0, 1], [0, 0, -1]]  # Local quantization axes in site order.
    limits = dict(max_clusters=2_000_000, kernel_cache_bytes=2 * 1024**3)
    calc = glc.ising(model, order=order, axes=axes, algorithm='sites', symmetry=True, limits=limits)
    calc.add_observable("spin", glc.spin("z"))
    calc.add_static_structure_factor({"S0": glc.spin(direction)}, pairs=[{'a': 0, 'b': 0, 'delta': [2]}])
    data[name] = calc.run(threads=2).to_dict()

with open("result.json", "w") as f:
    json.dump(data, f, allow_nan=False)
