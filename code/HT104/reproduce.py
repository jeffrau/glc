"""Collins, Tables I-III. Isothermal (v) and equal-time (w) ranges in cubic units."""
import json
import glc

cells = {
    "sc": (glc.unit_cell([1,0,0], [-1,1,0], [-1,0,1]), 1/3),  # (111) planes
    "bcc": (glc.unit_cell([.5,.5,.5], [0,1,0], [0,0,1]), 1/4),
    "fcc": (glc.unit_cell([.5,.5,0], [0,.5,.5], [0,.5,-.5]), 1/4),
}
# No four-step path crosses more than four planes. Nine layers avoid aliasing.
layers = [0,1,2,3,4,-4,-3,-2,-1]
data = {}
for name, (cell, spacing2) in cells.items():
    cell.add_site([0,0,0])
    for spin in (0.5, 1, 1.5, 2, 2.5, 3):
        model = glc.model(cell, spin=spin)
        model.add_exchange(glc.neighbours(cell), -2)
        model, _ = glc.supercell(model, [9,1,1])
        # Two field derivatives consume two powers of beta.
        calc = glc.high_temperature(model, order=6, symmetry=True, algorithm=("abstract_graphs" if spin in (.5,1) else "clusters"))
        calc.add_observable("origin", glc.spin("z", site=model.cell.sites[0]))
        signs = {"v": 1} if name == "fcc" else {"v": 1, "vp": -1}
        for tag, sign in signs.items():
            for n in (0, 2):
                weights = [sign**j * j**n for j in layers]
                calc.add_observable(tag+str(n), glc.spin("z", weights=weights))
        r = calc.run(threads=4)
        for tag, sign in signs.items():
            u, v = [glc.Series(r.susceptibility("origin", tag+str(n)).coefficients[1:])
                    for n in (0, 2)]
            data[f"{name}_{spin}_{tag}"] = [sign**n * spacing2/2 * c
                                            for n,c in enumerate((v/u).coefficients)]


# Cubic symmetry lets us take the equal-time derivative along x in primitive cells.
cells = {
    "sc": glc.unit_cell([1,0,0], [0,1,0], [0,0,1]),
    "bcc": glc.unit_cell([-.5,.5,.5], [.5,-.5,.5], [.5,.5,-.5]),
    "fcc": glc.unit_cell([0,.5,.5], [.5,0,.5], [.5,.5,0]),
}
for name, cell in cells.items():
    cell.add_site([0,0,0])
    # Only SC and BCC admit a sign change across every nearest-neighbour link.
    q = {"w": [0,0,0]}
    if name != "fcc":
        q["wp"] = [.5,.5,.5]
    for spin in (0.5, 1, 1.5, 2, 2.5, 3):
        model = glc.model(cell, spin=spin)
        model.add_exchange(glc.neighbours(cell), -2)
        calc = glc.high_temperature(model, order=4, symmetry=True, algorithm=("abstract_graphs" if spin in (.5,1) else "clusters"))
        calc.add_static_structure_factor({"z": glc.spin("z")}, momenta=list(q.values()))
        result = calc.run(threads=4)
        for label, k in q.items():
            xi = result.correlation_length_squared("z", momentum=k, direction=[1,0,0])
            sign = -1 if label == "wp" else 1   # Reverse J for the AF series.
            data[f"{name}_{spin}_{label}"] = [sign**n*c for n,c in enumerate(xi.coefficients)]

with open("result.json", "w") as f:
    json.dump(data, f, allow_nan=False)
