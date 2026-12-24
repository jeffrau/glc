"""Kondo necklace, Δ = 1. One local spin s and one itinerant spin τ per cell."""
import json
import glc

axes = [[1,0,0], [0,1,0], [0,0,1]]
results = {}
for d in (1, 2, 3):
    cell = glc.unit_cell(*axes, dimension=d)
    t, s = cell.add_site([0]*d), cell.add_site([.25]*d)
    local = cell.bond(t, s, [0]*d)
    edges = [cell.bond(t, t, v[:d]) for v in axes[:d]]
    for name, y, z in [("XY", 1, 0), ("XXZ", 1, .5), ("check", 1, .75), ("Heisenberg", 1, 1), ("XYZ", .5, .25)]:
        model = glc.model(cell, spin=0.5)
        model.add_exchange(local, 1)  # Singlet reference. Only τ spins couple between cells.
        model.add_exchange(edges, [[1,0,0], [0,y,0], [0,0,z]])

        order = 8 if d == 1 and name == "Heisenberg" else 4  # Table III and Eq. (16).
        calc = glc.local_product(model, blocks=[[t,s]], order=order)
        row = dict(energy=calc.run(threads=1).energy.coefficients)  # Per spin.
        results[f"{d}D {name}"] = row

        if name == "XYZ":
            # Separate bond expectations for all six correlations in Appendix C.
            for bond, kind in [(local, "local"), (edges[0], "edge")]:
                for axis, v in zip("xyz", axes):
                    tensor = [[a*b for a in v] for b in v]
                    calc = glc.local_product(model, blocks=[[t,s]], order=3)
                    calc.add_observable("pair", glc.bond_operator([bond], tensor))
                    r = calc.run(threads=1)
                    row[kind + axis] = r.expectation("pair", per="cell").coefficients
        else:
            # Keep every hopping and check the antiferromagnetic point separately.
            calc = glc.local_product(model, blocks=[[t,s]], order=3)
            calc.add_excitations()
            r = calc.run(threads=1)
            row["hopping"] = r.to_dict()["hopping"]
            row["af"] = r.branches([.5]*d)

# Eq. (18). Periodic along the chains, open across the rungs.
for n in (2, 3, 4):
    cell = glc.unit_cell([1])
    pairs = [[cell.add_site([0]), cell.add_site([.25])] for _ in range(n)]
    for x in (0, .5, 1):
        model = glc.model(cell, spin=0.5)
        for i, (t, s) in enumerate(pairs):
            model.add_exchange(t, s, [0], 1)
            model.add_exchange(t, t, [1], 1)
            if i:
                model.add_exchange(pairs[i-1][0], t, [0], x)  # x = J′/J
        calc = glc.local_product(model, blocks=pairs, order=4)
        results[f"ladder {n} x={x}"] = dict(energy=calc.run(threads=1).energy.coefficients)

with open("result.json", "w") as f:
    json.dump(results, f, allow_nan=False)
