"""Table I arrows, rightward links first, then downward links in row order."""
import json
import glc

patterns = ["+--++--+", "+--++-+-", "++--+-+-", "-++-+--+", "+-+-+--+",
            "+-+-+-+-", "+++++-+-", "+-+-++--", "+-+-++++", "++++++++"]
cell = glc.unit_cell([2,0], [0,2])
sites = [cell.add_site([i%2,i//2]) for i in range(4)]
links = [cell.bond(s, sites[i^1], [i%2,0]) for i,s in enumerate(sites)]
links += [cell.bond(s, sites[i^2], [0,i//2]) for i,s in enumerate(sites)]
data = {}
for spin in (0.5, 1, 1.5):
    for case, arrows in enumerate(patterns, 1):
        # Two magnitudes separate D² and D⁴. Reverse arrows as a control.
        for D in (0, 1, -1, 2):
            model = glc.model(cell, spin=spin)
            for bond, arrow in zip(links, arrows):
                d = D if arrow == "+" else -D
                model.add_exchange(bond, [[-2,-2*d,0],[2*d,-2,0],[0,0,-2]])
            calc = glc.high_temperature(model, order=5, symmetry=True)
            calc.add_observable("z", glc.spin("z"))  # Parallel to D.
            calc.add_observable("x", glc.spin("x"))  # Perpendicular.
            r = calc.run(threads=4)
            data[f"{spin}_{case}_{D}"] = dict(C=r.heat_capacity().coefficients,
                                             z=r.susceptibility("z").coefficients,
                                             x=r.susceptibility("x").coefficients)

with open("result.json", "w") as f:
    json.dump(data, f, allow_nan=False)
