"""Tables 1–3. Uniform and staggered susceptibility per spin for S = ½, 1 and 3/2."""
import json
import glc

sc = [[1, 1, 0], [1, -1, 0], [1, 0, 1]]
bcc = [[1, 0, 0], [0, 1, 0], [0, 0, 1]]
data = {}
for lattice, axes, offset in [("sc", sc, [0.5, 0.5, 0]), ("bcc", bcc, [0.5, 0.5, 0.5])]:
    cell = glc.unit_cell(*axes, coordinates="fractional")
    cell.add_site([0, 0, 0])
    cell.add_site(offset)  # The other Néel sublattice.
    for spin, order in [(.5,10), (1,10 if lattice=="sc" else 9), (1.5,9 if lattice=="sc" else 8)]:
        for label, J, weights in [("uniform", -1, [1, 1]), ("staggered", 1, [1, -1])]:
            model = glc.model(cell, spin=spin)
            model.add_exchange(glc.neighbours(cell), J)
            # Cubic orbits exceed 100,000. At order ten the S=1 blocks need extra workspace.
            limits = dict(max_clusters=12_000_000)
            if order >= 9:
                limits["max_local_workspace_bytes"] = 16 * 1024**3
            calc = glc.high_temperature(model, order=order + int(spin == .5 and lattice == "sc" and J == -1), symmetry=True, limits=limits)
            calc.add_observable("z", glc.spin("z", weights=weights))
            key = f"{lattice}_{int(2*spin)}_{label}"  # Match the original table keys.
            data[key] = calc.run(threads=2).susceptibility("z").coefficients

with open("result.json", "w") as f:
    json.dump(data, f, allow_nan=False)
