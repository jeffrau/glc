import json, glc
outputs = {}

from math import sqrt

# Local z lies along the tetrahedron normals. x,y use the convention of Eq. (A1).
axes = [(1,1,1),(1,-1,-1),(-1,1,-1),(-1,-1,1)]
u,v,w = [0,.5,.5],[.5,0,.5],[.5,.5,0]
cells = {
    "uniform": ([u,v,w], [1,1,-1,-1]),
    "stripe": ([[0,1,1],v,w], [1,1,-1,-1, -1,1,-1,1]),
    "kagome": ([[.5,.5,1],[-.5,1,.5],w], [1,-1,-1,1, 1,-1,1,-1, 1,1,-1,-1]),
}
# zeta from Eq. (A2). Only Jzz and Jz± are nonzero here.
p = complex(0.5,sqrt(3)/2)
zeta = [[0,-1,p,p.conjugate()], [-1,0,p.conjugate(),p],
        [p,p.conjugate(),0,-1], [p.conjugate(),p,-1,0]]

data = {}
for name,(vectors,signs) in cells.items():
    cell = glc.unit_cell(*vectors)
    for k in range(len(signs)//4):
        for x,y,z in axes:
            cell.add_site([x/8,k/2+y/8,k/2+z/8])
    model = glc.model(cell,spin=0.5)
    for bond in glc.neighbours(cell):
        q = zeta[bond.a.index%4][bond.b.index%4]
        a,b = 2*q.real, -2*q.imag
        model.add_exchange(bond,[[0,0,a],[0,0,b],[a,b,1]])

    # Third neighbours with an intervening spin differ from those across a hexagon.
    # A bond midpoint is occupied when it equals a basis position modulo the cell.
    third = {"line": [], "hexagon": []}
    for bond in glc.neighbours(cell, shell=3):
        mid = [(a+b+t)/2 for a,b,t in zip(bond.a.position,bond.b.position,bond.shift)]
        filled = any(all(abs(x-y-round(x-y)) < 1e-9 for x,y in zip(mid,s.position)) for s in cell.sites)
        third["line" if filled else "hexagon"].append(bond)
    # Zero couplings let the probes measure the reference pattern without changing H.
    model.add_exchange(third["line"] + third["hexagon"], 0)
    for kind,bonds in third.items():
        calc = glc.ising(model, axes=[[0,0,s] for s in signs], order=2, algorithm="sites")
        calc.add_observable("zz",glc.bond_operator(bonds,[[0,0,0],[0,0,0],[0,0,1]]))
        r = calc.run(threads=3)
        data[name+"_"+kind] = dict(energy=r.energy.coefficients, zz=r.expectation("zz").coefficients)

outputs["base"] = data

cell = glc.unit_cell([6])
sites = [cell.add_site([i]) for i in range(6)]
signs = [1,-1]*3
data = {}
for case in ["all", "one", "twist"]:
    for h in ["1/1000000", "1/10000000000", "1/100000000000000"]:
        model = glc.model(cell, spin=0.5, field=[0,0,h])
        for i,site in enumerate(sites):
            # Either all six sites or a single site pins the alternating configuration.
            model.set_g(site, signs[i] if case != "one" or i == 0 else 0)
            # Jzz = 1. The paper's -Jpm convention gives -2 on x and y.
            # Reversing one XY link should cancel the two ways around the ring.
            t = 2 if case == "twist" and i == 0 else -2
            model.add_exchange(site, sites[(i+1)%6], [0], [[t,0,0],[0,t,0],[0,0,1]])

        calc = glc.ising(model, axes=[[0,0,s] for s in signs], order=6,
                         algorithm="sites", arithmetic="rational")
        data[f"{case}_{h}"] = calc.run(threads=3).energy_per_cell.coefficients

outputs["ring"] = data

cell = glc.unit_cell([0,.5,.5], [.5,0,.5], [.5,.5,0])
axes = [(1,1,1),(1,-1,-1),(-1,1,-1),(-1,-1,1)]
sites = [cell.add_site([x/8 for x in u]) for u in axes]
p = complex(0.5,sqrt(3)/2)
zeta = [[0,-1,p,p.conjugate()], [-1,0,p.conjugate(),p],
        [p,p.conjugate(),0,-1], [p.conjugate(),p,-1,0]]

# Turn on one exchange at a time, then use the rounded local fit from Eq. (5).
data = {}
for zz,pm,pp,zp in [(1,0,0,0),(0,1,0,0),(0,0,1,0),(0,0,0,1),(.17,.05,.05,-.14)]:
    g,z = 4.32,1.80
    model = glc.model(cell,spin=0.5)
    for site,(i,j,k) in zip(sites,axes):
        # Columns map the local spin axes a, e cross a, e into cubic magnetic moments.
        model.set_g(site,[[-2*i*g/sqrt(6),0, i*z/sqrt(3)],
                          [j*g/sqrt(6),-j*g/sqrt(2),j*z/sqrt(3)],
                          [k*g/sqrt(6), k*g/sqrt(2),k*z/sqrt(3)]])
    for bond in glc.neighbours(cell):
        q = zeta[bond.a.index][bond.b.index]
        a,b = 2*q.real, -2*q.imag  # gamma = -conjugate(zeta) in Eq. (A2).
        model.add_exchange(bond,[[-2*pm-pp*a, pp*b, zp*a],
                                 [pp*b, -2*pm+pp*a, zp*b],
                                 [zp*a, zp*b, zz]])

    calc = glc.high_temperature(model, order=3)  # Through beta² in susceptibility.
    for name,axis in zip("xyz",[[1,0,0],[0,1,0],[0,0,1]]):
        calc.add_observable(name,glc.moment(axis))
    r = calc.run(threads=3)
    data[f"{zz},{pm},{pp},{zp}"] = {k:r.susceptibility(k).coefficients for k in "xyz"}

outputs["local"] = data

cell = glc.unit_cell([0,.5,.5], [.5,0,.5], [.5,.5,0])
axes = [(1,1,1),(1,-1,-1),(-1,1,-1),(-1,-1,1)]
sites = [cell.add_site([x/8 for x in u]) for u in axes]
data = {}
for exchanges in [[-.09,-.22,-.29,.01], [1,0,0,0], [0,1,0,0], [0,0,1,0], [0,0,0,1]]:
    # The four unit exchanges isolate each coefficient of the Weiss temperature.
    a,b,c,d = exchanges
    J = {(0,1): [[b,d,d],[-d,a,c],[-d,c,a]], (2,3): [[b,-d,d],[d,a,-c],[-d,-c,a]],
         (0,2): [[a,-d,c],[d,b,d],[c,-d,a]], (1,3): [[a,d,-c],[-d,b,d],[-c,-d,a]],
         (0,3): [[a,c,-d],[c,a,-d],[d,d,b]], (1,2): [[a,-c,d],[-c,a,-d],[-d,d,b]]}
    for g,z in [(4.32,1.8), (1,0), (0,1), (1,1)]:
        model = glc.model(cell, spin=0.5)
        for site,u in zip(sites,axes):
            model.set_g(site, [[g*(i==j)+(z-g)*u[i]*u[j]/3 for j in range(3)] for i in range(3)])
        for bond in glc.neighbours(cell):
            model.add_exchange(bond,J[bond.a.index,bond.b.index])
        # The beta^2 susceptibility term requires the third-order log partition function.
        calc = glc.high_temperature(model, order=3)
        for name,axis in zip("xyz",[[1,0,0],[0,1,0],[0,0,1]]):
            calc.add_observable(name,glc.moment(axis))
        r = calc.run()
        chi = {k:r.susceptibility(k).coefficients for k in "xyz"}
        data[f"{a},{b},{c},{d};{g},{z}"] = chi

outputs["weiss"] = data

with open("result.json", "w") as f:
    json.dump(outputs, f, default=str, allow_nan=False)
