import json, glc
outputs = {}
"""Schmidt, Dusuel and Vidal, Eqs. (11)–(15) and Fig. 5. Set Jz = 1/2."""

def hop(t):
    # A single spin flip hops with amplitude t under XY exchange 2t.
    return [[2*t,0,0],[0,2*t,0],[0,0,0]]

data = {}
for flux, signs, slope in [("free", [1], 0), ("full", [1,-1], 0),
                           ("rows", [1,1,-1,-1], 1), ("bands", [1,1,-1,-1], 0)]:
    # Plaquette flux is the product of the x-link signs in adjacent layers.
    n = len(signs)
    cell = glc.unit_cell([1,-slope], [0,n])
    dimers = [(cell.add_site([0,i]),cell.add_site([0.25,i])) for i in range(n)]
    # Unequal exchanges distinguish the two pair couplings. Shifting a single
    # strong bond measures local Czz by differentiation, including Fig. 5.
    cases = [(1,0), (0.5,0)]
    if flux in ("free","rows"):
        cases += [(1,d) for d in [-0.002,-0.001,0.001,0.002]]
    for y,d in cases:
        model = glc.model(cell, spin=0.5, field=[0,0,5])
        strong = []
        for i,(a,b) in enumerate(dimers):
            z = 0.5+d if i==0 else 0.5
            strong.append(model.add_exchange(a,b,[0,0],hop(2*z)))
            # Choose negative weak hoppings to put the free minimum at k = 0.
            model.add_exchange(b,dimers[(i+slope)%n][0],[1,(i+slope)//n],hop(-2*signs[i]))
            model.add_exchange(b,dimers[(i+1)%n][0],[0,(i+1)//n],hop(-2*y))
        calc = glc.local_product(model, blocks=dimers, strong=strong, order=4 if d else 6)
        calc.add_excitations()
        result = calc.run(threads=3)
        hops = result.hopping
        traces = [[v.real for v in hops[i,i,(0,0,0)]] for i in range(n)]
        bands = []
        if flux=="free" and d==0:
            for q in [[0,0],[0.5,0],[0,0.5],[0.25,0.25],[0.25,-0.25]]:
                bands.append([q,result.band_series(q).coefficients])
        data[f"{flux}_{y}_{d}"] = dict(diagonal=traces, bands=bands)

outputs["base"] = data

"""DHF026 Fig. 2. Energy of two vortices on a vortex-free background."""

def hop(t):
    return [[2*t,0,0],[0,2*t,0],[0,0,0]]  # Single spin flip hops with amplitude t.

# At order eight an interaction spans at most two plaquette steps.
# Four cells per direction keep periodic images outside that range.
order = 8
length = 4
cell = glc.unit_cell([length,0],[0,length])
sites = {(x,y):(cell.add_site([x,y]),cell.add_site([x+0.25,y]))
         for x in range(length) for y in range(length)}

# Reverse the hopping signs along a string. Only its two ends carry flux.
# The lists give the origins of the crossed x links and y links in Fig. 1.
data = {}
for name, xs, ys in [("vacuum", [], []),
                     ("far", [(2,1),(2,2)], [(1,0),(2,0)]),
                     ("edge", [], [(1,0)]),
                     ("vertical", [(1,1)], [(1,0)]),
                     ("horizontal", [(1,0)], [(1,0)])]:
    model = glc.model(cell, spin=0.5, field=[0,0,4])
    strong = []
    for (x,y),(a,b) in sites.items():
        strong.append(model.add_exchange(a,b,[0,0],hop(1)))  # 2 Jz = 1.
        dx, i = divmod(x+1,length)
        dy, j = divmod(y+1,length)
        model.add_exchange(b,sites[i,y][0],[dx,0],hop(-2 if (x,y) in xs else 2))
        model.add_exchange(b,sites[x,j][0],[0,dy],hop(-2 if (x,y) in ys else 2))
    # Sixteen dimers give over 160,000 clusters, above the default 100,000.
    calc = glc.local_product(model, blocks=list(sites.values()), strong=strong, order=order,
                             limits=dict(max_clusters=250_000))
    calc.add_excitations()
    hops = calc.run(threads=12).hopping
    data[name] = [[v.real for v in hops[i,i,(0,0,0)]] for i in range(len(sites))]

outputs["vortices"] = data

with open("result.json", "w") as f:
    json.dump(outputs, f, default=str, allow_nan=False)
