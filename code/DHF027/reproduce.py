import json, glc
outputs = {}
"""Dusuel, Schmidt and Vidal. Transition weights of the Kitaev hopping problem."""

def hop(t):
    # XY exchange 2t hops a single spin flip with amplitude t.
    return [[2*t, 0, 0], [0, 2*t, 0], [0, 0, 0]]

# A closed path of length six through the origin stays within three dimer steps.
cell = glc.unit_cell([8, 0], [0, 8])
sites = {(x,y): (cell.add_site([x,y]), cell.add_site([x+0.25,y]))
         for x in range(-3,4) for y in range(-3,4) if abs(x)+abs(y) <= 3}
probes = {f"s{i}": glc.spin([2, 0, 0], site=site) for i, site in enumerate(cell.sites)}
data = {}
# Jz = 1/2, Jx = x lambda, Jy = y lambda. Unequal ratios resolve the mixed terms.
for x, y in [(1,0), (0,1), (1,1), (1,0.5), (0.5,1), (0.75,0.5)]:
    for op in ["vacuum", "full", "z", "y"]:
        # The field isolates the polarized vacuum of the auxiliary XY model.
        model = glc.model(cell, spin=0.5, field=[0,0,6])
        strong = []
        for (i,j), (a,b) in sites.items():
            strong.append(model.add_exchange(a, b, [0,0], hop(1)))
            # A z flip changes both incoming links. The y operation changes
            # incoming x and outgoing y. Alternating x signs give uniform vortices.
            if (i+1,j) in sites:
                flip = (op in ("z","y") and (i+1,j) == (0,0)) or (op == "full" and j%2)
                model.add_exchange(a, sites[i+1,j][1], [0,0], hop(-2*x if flip else 2*x))
            if (i,j+1) in sites:
                flip = (op == "z" and (i,j+1) == (0,0)) or (op == "y" and (i,j) == (0,0))
                model.add_exchange(a, sites[i,j+1][1], [0,0], hop(-2*y if flip else 2*y))

        # The two band projectors coincide at zeroth order, so their squared
        # difference through order six only needs transition tensors through five.
        calc = glc.local_product(model, blocks=list(sites.values()), strong=strong, order=5)
        calc.add_excitations(momenta=[[0,0]], evaluate_at=0)
        calc.add_dynamical_structure_factor(probes)
        r = calc.run(threads=3)
        point = r.spectrum([[0,0]], at=0)[0]
        data[f"{x}_{y}_{op}"] = point["total_tensor_series"]

outputs["base"] = data

"""Dusuel, Schmidt and Vidal, Eq. (17). No-fermion probability after m spin flips."""

def hop(t):
    # The hopping of a single reversed spin is half the XY coupling.
    return [[2*t,0,0], [0,2*t,0], [0,0,0]]

data = {}
for m in [1, 2, 3, 4, 25]:  # Figure 3 has three flips. The experimental estimate uses 25.
    string = [(k,-k) for k in range(m)]  # Horizontal step n1 - n2.
    # Only the endpoints of changed bonds enter the first-order difference.
    points = set(string) | {(x-1,y) for x,y in string} | {(x,y-1) for x,y in string}
    cell = glc.unit_cell([30,0], [0,30])
    sites = {p: (cell.add_site(p), cell.add_site([p[0]+0.25,p[1]])) for p in sorted(points)}
    probes = {f"s{i}": glc.spin([2, 0, 0], site=site) for i, site in enumerate(cell.sites)}
    for y in [1, 0.5]:  # Jx = lambda, Jy = y lambda, Jz = 1/2.
        for sign in [1, -1]:  # Conjugating by the string reverses both incoming links.
            model = glc.model(cell, spin=0.5, field=[0,0,6])
            strong = []
            for (i,j), (a,b) in sites.items():
                strong.append(model.add_exchange(a, b, [0,0], hop(1)))
                for target, t in [((i+1,j), 2), ((i,j+1), 2*y)]:
                    if target in sites:
                        model.add_exchange(a, sites[target][1], [0,0], hop(sign*t))

            calc = glc.local_product(model, blocks=list(sites.values()), strong=strong, order=1)
            calc.add_excitations(momenta=[[0,0]], evaluate_at=0)
            calc.add_dynamical_structure_factor(probes)
            r = calc.run(threads=3)
            data[f"{m}_{y}_{sign}"] = r.spectrum([[0,0]], at=0)[0]["total_tensor_series"]

outputs["strings"] = data

with open("result.json", "w") as f:
    json.dump(outputs, f, default=str, allow_nan=False)
