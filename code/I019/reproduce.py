"""Quantum Phase Transitions in Two-Dimensional Spin Systems with Ladder, Plaquette and Mixed-Spin Structures"""
import json

import glc

data = {}
# Each entry gives the strong block size, ordering vector, and external
# links (left spin, right spin, cell shift) at strength 1 and alpha.
x, y = [1, 0], [0, 1]
ladder = [(0, 0, x), (1, 1, x)]
patterns = {
    "I":   (2, [0.5, 0], ladder, [(1, 0, y)]),
    "II":  (2, [0.5, 0], [(1, 0, y)], ladder),
    "III": (4, [0, 0], [(1, 0, x), (2, 3, x)], [(3, 0, y), (2, 1, y)]),
    "IV":  (4, [0.5, 0.5], [(2, 0, x)], [(3, 1, y)]),
    "V":   (3, [0.5, 0.5], [(2, 0, x)], [(0, 0, y), (1, 1, y), (2, 2, y)]),
    "VI":  (3, [0.5, 0], [(2, 0, x)], [(1, 0, y), (2, 1, y), (0, 2, [-1, 1])]),
}
limits = dict(max_clusters=3_000_000, max_local_workspace_bytes=10 * 1024**3)
for name, (size, q, unit, scaled) in patterns.items():
    cell = glc.unit_cell([1, 0], [0, 1])
    s = [cell.add_site([0, 0]) for _ in range(size)]
    spin = {s[0]: 0.5, s[1]: 1, s[2]: 0.5} if size == 3 else 0.5
    for a in (0, 2, 5, 10):
        model = glc.model(cell, spin=spin)
        for i in range(size-1):
            model.add_exchange(s[i], s[i+1], [0, 0], 1)
        if size == 4:  # Close the plaquette.
            model.add_exchange(s[3], s[0], [0, 0], 1)
        for j, links in [(1, unit), (a/10, scaled)]:
            if j:
                for i, k, shift in links:
                    model.add_exchange(s[i], s[k], shift, j)
        calc = glc.local_product(model, order=8 if size == 2 else 4, blocks=[s], limits=limits)
        staggered = glc.spin("z", weights=[(-1)**i for i in range(size)])
        calc.add_static_response(staggered, wavevector=q)
        data[f"blocks_{name}_a{a}"] = calc.run(threads=14).to_dict()

with open("result.json", "w") as f:
    json.dump(data, f, allow_nan=False)
