import json, glc
outputs = {}
"""DHF028, isolated dimers. J′ = 1/2 and J = λ in the fixed-flux spectrum."""

def hop(t):
    # This antisymmetric exchange gives one spin flip an imaginary hopping i t.
    return [[0,-2*t,0],[2*t,0,0],[0,0,0]]

data = {}
# Each row lists the triangle fluxes (123 and 456) and the sign of the 1–4 link.
for name, pattern in {"free":[(1,1,1)], "reversed":[(-1,-1,1)],
                      "full":[(-1,-1,1),(-1,-1,-1)], "alternating":[(1,-1,1)],
                      "stripes":[(1,1,1),(-1,-1,1)], "offset":[(1,-1,1),(-1,1,1)]}.items():
    rows = len(pattern)
    cell = glc.unit_cell([1,0],[0,rows])
    sites = [[cell.add_site([0,y]) for _ in range(6)] for y in range(rows)]
    model = glc.model(cell, spin=0.5, field=[0,0,4])  # Uniform one-flip energy offset.
    dimers = []
    for y,(a,b,c,d,e,f) in enumerate(sites):
        up, down, link = pattern[y]
        for i,j,k,s in [(a,b,c,up),(d,e,f,down)]:
            model.add_exchange(i,j,[0,0],hop(2*s))
            model.add_exchange(j,k,[0,0],hop(2*s))
            model.add_exchange(k,i,[0,0],hop(2*s))
        # The three strong links of Eq. (5). Alternating the first link
        # between rows flips every dodecagon without changing a triangle.
        prev, row = divmod(y-1,rows)
        for i,j,shift,s in [(a,d,[-1,0],link), (b,sites[row][4],[0,prev],1), (c,f,[0,0],1)]:
            model.add_exchange(i,j,shift,hop(s))
            dimers.append([i,j.at(shift)])
    calc = glc.local_product(model, blocks=dimers, order=8)
    calc.add_excitations()  # Lower one-flip mode of each strong bond.
    hops = calc.run(threads=3).hopping
    data[name] = [[v.real for v in hops[i,i,(0,0,0)]] for i in range(len(dimers))]

outputs["base"] = data

"""DHF028 Eqs. (32)–(33). Vary one bond in alternating dodecagon fluxes."""

def hop(t):
    return [[0,-2*t,0],[2*t,0,0],[0,0,0]]  # One-flip hopping i t.

cell = glc.unit_cell([1,0],[0,2])
sites = [[cell.add_site([0,y]) for _ in range(6)] for y in range(2)]
data = {}
# Change one copy of link 14, 25 or 31 in the two-row cell. The two step
# sizes let the comparison cancel the leading error of the central difference.
for link, row in [("14",0),("25",0),("25",1),("31",0),("31",1)]:
    for step in [-0.002,-0.001,0.001,0.002]:
        model = glc.model(cell, spin=0.5, field=[0,0,4])
        dimers = []
        for y,(a,b,c,d,e,f) in enumerate(sites):
            delta = step if y==row else 0
            sign = (-1)**y  # Only triangle 123 changes flux from row to row.
            for i,j,s in [(a,b,sign),(b,c,sign),(d,e,1),(e,f,1),(f,d,1)]:
                model.add_exchange(i,j,[0,0],hop(2*s))
            model.add_exchange(c,a,[0,0],hop(2*sign*(1+delta*(link=="31"))))
            # J′ = 1/2 on the strong dimers. The first two cross a cell boundary.
            for i,j,shift,label in [(a,d,[-1,0],"14"),(b,sites[1-y][4],[0,y-1],"25"),(c,f,[0,0],"36")]:
                model.add_exchange(i,j,shift,hop(1+2*delta*(link==label)))
                dimers.append([i,j.at(shift)])
        calc = glc.local_product(model, blocks=dimers, order=6)
        calc.add_excitations()
        hops = calc.run(threads=3).hopping
        data[f"{link}_{row}_{step}"] = [[v.real for v in hops[i,i,(0,0,0)]] for i in range(6)]

outputs["bonds"] = data

"""DHF028, Eqs. (48)–(49). Triangle limit with J = 1/(2√3) and J′ = λ."""
from math import sqrt

def hop(t):
    return [[0,-2*t,0],[2*t,0,0],[0,0,0]]  # Imaginary one-flip hopping i t.

cell = glc.unit_cell([1,0],[0,1])
a,b,c,d,e,f = [cell.add_site([0,0]) for _ in range(6)]
data = {}
for sign in [1,-1]:  # Reverse both triangle fluxes to test time reversal.
    model = glc.model(cell, spin=0.5, field=[0,0,4])
    for i,j in [(a,b),(b,c),(c,a),(d,e),(e,f),(f,d)]:
        model.add_exchange(i,j,[0,0],hop(sign/sqrt(3)))
    model.add_exchange(a,d,[-1,0],hop(2))
    model.add_exchange(b,e,[0,-1],hop(2))
    model.add_exchange(c,f,[0,0],hop(2))

    # One flip on an isolated triangle costs 3, 4 or 5 including the shift of 4.
    for level in [1,2]:
        calc = glc.local_product(model, blocks=[[a,b,c],[d,e,f]], order=2)
        calc.add_excitations(levels=[[level],[level]])
        r = calc.run(threads=3)
        hops = [[i,j,d,[[z.real,z.imag] for z in c]] for (i,j,d),c in r.hopping.items()]
        # The Γ point splits at order one. Both Dirac points split at order two.
        bands = r.band_branches([[0,0],[1/3,-1/3],[-1/3,1/3]])
        data[f"{sign}_{level}"] = dict(hopping=hops,bands=bands)

outputs["triangles"] = data

with open("result.json", "w") as f:
    json.dump(outputs, f, default=str, allow_nan=False)
