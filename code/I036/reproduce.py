"""Alternating spin-half and spin-one ferrimagnets. Table I, Table II and Figs. 1–2."""
import json
import glc

axes = [[0,0,1], [0,0,-1]]
data = {}
for name, order, mag_order in [("chain",22,18), ("square",14,10), ("sc",12,8)]:
    if name == "chain":
        cell = glc.unit_cell([1])
        a, b = cell.add_site([0]), cell.add_site([.5])
    else:
        c = [0,0,1] if name == "square" else [1,0,1]
        dim = 2 if name == "square" else 3
        cell = glc.unit_cell([1,1,0], [1,-1,0], c, dimension=dim, coordinates="fractional")
        a, b = cell.add_site([0,0,0]), cell.add_site([.5,.5,0])
    model = glc.model(cell, spin={a:.5, b:1})
    model.add_exchange(glc.neighbours(cell), 1)
    calc = glc.ising(model, order=order, axes=axes, algorithm="sites", symmetry=True,
                     limits=dict(max_clusters=12_000_000))
    calc.add_observable("M1", glc.spin("z", weights=[2,0]))
    bulk = calc.run(threads=2 if name=="chain" else 16)

    # The long chain needs about 42 GiB of memory. Use a single worker there.
    calc = glc.ising(model, order=mag_order, axes=axes, algorithm="sites",
                     symmetry=name!="square", limits=dict(max_clusters=1_500_000,
                                                        max_support_workspace_bytes=64*1024**3))
    if name == "square":
        calc.add_observable("spin", glc.spin("z", weights=[2,0]))
        calc.add_excitations(momenta=[[0,0,0]])
        bands = calc.run(threads=2).to_dict()["hopping"]
    else:
        calc.add_excitations()
        r = calc.run(threads=1 if name=="chain" else 12)
        bands = r.branches([0] if name=="chain" else [0,0,0])
    data["ferri_"+name] = dict(energy=bulk.energy.coefficients,
                              M1=bulk.expectation("M1").coefficients, magnons=bands)

with open("result.json", "w") as f:
    json.dump(data, f, allow_nan=False)
