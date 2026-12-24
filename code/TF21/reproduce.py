"""K-layer Ising toric code. The same dual model on both sides of Eq. (11)."""
import json
import glc

data = {}
for k in (3,4):
    cell = glc.unit_cell([1,0,0],[0,1,0],[0,0,1], dimension=2)
    sites = [cell.add_site([0,0,i/k]) for i in range(k-1)]
    model = glc.model(cell, spin=0.5, field=[0,0,2])
    for u in sites[1:-1]:  # Only the endpoints have fields −J_s σᶻ.
        model.set_g(u, [[0,0,0],[0,0,0],[0,0,0]])
    for a,b in zip(sites,sites[1:]):
        model.add_exchange(a,b,[0,0],[[0,0,0],[0,0,0],[0,0,-4]])
    for a in sites:
        for step in ([1,0],[0,1]):
            model.add_exchange(a,a,step,[[-4,0,0],[0,0,0],[0,0,0]])

    limits = dict(max_clusters=7000000)
    small = glc.local_product(model, blocks=[sites], order=12 if k==3 else 11,
                              symmetry=True, limits=limits)
    large = glc.ising(model, axes=[[1,0,0]]*(k-1), order=11 if k==3 else 10,
                      algorithm="sites", symmetry=True, limits=limits)
    high = glc.ising(model, axes=[[1,0,0]]*(k-1), order=8 if k==3 else 7,
                     algorithm="sites", symmetry=True)
    high.add_excitations()
    data[f"K{k} high"] = dict(energy=large.run(threads=8).energy_per_cell.coefficients,
                               gamma=high.run(threads=1).branches([0,0]))
    low = glc.ising(model, axes=[[0,0,1]]*(k-1), order=10 if k==3 else 9,
                    algorithm="sites", symmetry=True, limits=limits, arithmetic="rational")
    low.add_excitations()
    r = low.run(threads=8)
    hops = r.hopping
    assert all(a == b for a,b,d in hops)
    planes = [list(map(sum, zip(*(v for (a,b,d),v in hops.items() if a == j), strict=True)))
              for j in range(k-1)]
    data[f"K{k} low"] = dict(energy=small.run(threads=8).energy_per_cell.coefficients,
                              rational=r.energy_per_cell.coefficients_text, planes=planes)
    if k == 3:
        block = glc.local_product(model, blocks=[sites], order=7)
        block.add_excitations()
        data["double"] = block.run(threads=1).branches([0,0])

for k in (5,6,9):
    cell = glc.unit_cell([1,0,0],[0,1,0],[0,0,1], dimension=2)
    sites = [cell.add_site([0,0,i/k]) for i in range(k-1)]
    model = glc.model(cell, spin=0.5, field=[0,0,2])
    for u in sites if k==9 else sites[1:-1]:  # Only the endpoints have fields −J_s σᶻ.
        model.set_g(u, [[0,0,0],[0,0,0],[0,0,0]])
    for a,b in zip(sites,sites[1:]):
        model.add_exchange(a,b,[0,0],[[0,0,0],[0,0,0],[0,0,-4]])
    for a in sites:
        for step in ([1,0],[0,1]):
            model.add_exchange(a,a,step,[[-4,0,0],[0,0,0],[0,0,0]])


    if k==9:
        # An eight-plane periodic stack has no winding paths at order two.
        model.add_exchange(sites[-1],sites[0],[0,0],[[0,0,0],[0,0,0],[0,0,-4]])
    phases = {"high":glc.ising(model, axes=[[1,0,0]]*(k-1), order=2)}
    if k != 9:
        phases["low"] = glc.local_product(model, blocks=[sites], order=2)
    for phase,c in phases.items():
        c.add_excitations()
        r = c.run(threads=1)
        data[f"K{k} {phase}"] = dict(energy=r.energy_per_cell.coefficients,
                                      gamma=r.branches([0,0]), off=r.branches([.25,0]))

with open("result.json","w") as f:
    json.dump(data, f, default=str, allow_nan=False)
