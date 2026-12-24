import json, glc
outputs = {}
"""DHF025 Appendix F. One-particle hopping in uniform or striped flux."""

def xy(j):
    # XY exchange gives hopping j/2 between single spin flips.
    return [[j,0,0],[0,j,0],[0,0,0]]

data = {}
for name, signs, diagonal in [("free", [1], 0), ("full", [1,-1], 0),
                              ("rows", [1,1,-1,-1], 1), ("bands", [1,1,-1,-1], 0)]:
    # The sign on the x link changes across a vortex plaquette.
    n = len(signs)
    cell = glc.unit_cell([1,-diagonal], [0,n])
    dimers = [(cell.add_site([0,i]), cell.add_site([0.25,i])) for i in range(n)]
    # A field of 4 shifts both one-flip bands up. The lower dimer level costs 3.
    model = glc.model(cell, spin=0.5, field=[0,0,4])
    strong = []
    for i, (a,b) in enumerate(dimers):
        strong.append(model.add_exchange(a,b,[0,0],xy(2)))
        model.add_exchange(b,dimers[(i+diagonal)%n][0],[1,(i+diagonal)//n],xy(4*signs[i]))
        model.add_exchange(b,dimers[(i+1)%n][0],[0,(i+1)//n],xy(4))
    # Four dimers per cell exceed the default 100,000 clusters at order ten.
    calc = glc.local_product(model, blocks=dimers, strong=strong, order=10,
                             limits=dict(max_clusters=1_000_000))
    calc.add_excitations()
    r = calc.run(threads=18)
    # Keep the whole effective hopping matrix, including the zero translation.
    data[name] = [[i, j, shift, [z.real for z in coeffs]]
                  for (i, j, shift), coeffs in r.hopping.items()]

outputs["base"] = data

"""Vidal, Schmidt and Dusuel. Pauli couplings Jz = 1/2, one of Jx, Jy nonzero."""

cell = glc.unit_cell([1])
a, b = cell.add_site([0]), cell.add_site([0.5])
data = {}
for axis in ("x", "y"):
    # Each Pauli matrix is twice the GLC spin. The active weak coupling is λ.
    model = glc.model(cell, spin=0.5)
    zz = model.add_exchange(a, b, [0], [[0,0,0],[0,0,0],[0,0,-2]])
    weak = [[-4,0,0],[0,0,0],[0,0,0]] if axis == "x" else [[0,0,0],[0,-4,0],[0,0,0]]
    link = model.add_exchange(b, a, [1], weak)
    probes = {"moment": glc.spin([0,0,2]),
              "strong": glc.bond_operator([zz.bond], [[0,0,0],[0,0,0],[0,0,4]]),
              "weak": glc.bond_operator([link.bond], [[-v for v in row] for row in weak])}
    for name, probe in probes.items():
        # All spins up fixes the conserved ZZ parity on every weak link.
        calc = glc.ising(model, axes=[[0,0,1]]*2, order=10, algorithm="sites", arithmetic="rational")
        calc.add_observable(name, probe)
        r = calc.run(threads=3)
        data[axis + "_" + name] = r.expectation(name, per="site" if name=="moment" else "cell").coefficients
    data[axis + "_energy"] = r.energy_per_cell.coefficients

# In the +XX sector on each strong dimer, ZZ acts as Z and each end X as X.
# One flip of this effective spin costs 1. The y chain follows by a z rotation.
cell = glc.unit_cell([1])
site = cell.add_site([0])
model = glc.model(cell, spin=0.5, field=[0,0,1])
model.add_exchange(site, site, [1], [[-4,0,0],[0,0,0],[0,0,0]])
calc = glc.ising(model, axes=[[0,0,1]], order=10, algorithm="sites", arithmetic="rational")
calc.add_excitations()
r = calc.run(threads=3)
data["dimer_energy"] = r.energy_per_cell.coefficients
data["hopping"] = {shift[0]: c for (_, _, shift), c in r.hopping.items()}

outputs["chains"] = data

"""Vidal, Schmidt and Dusuel, Eq. (65). Horizontal strings of one to four flips."""

def hop(t):
    # Pauli coupling J gives hopping t = 2J and hence XY exchange 2t.
    return [[2*t,0,0], [0,2*t,0], [0,0,0]]

# A horizontal step is n1 - n2. A closed walk with six hops stays within
# three steps of the flipped links. The open patch includes that margin.
string = [(k,-k) for k in range(4)]
cell = glc.unit_cell([12,0], [0,12])
sites = {(i,j): (cell.add_site([i,j]), cell.add_site([i+0.25,j]))
         for i in range(-3,7) for j in range(-6,4)
         if min(abs(i-x)+abs(j-y) for x,y in string) <= 3}
probes = {f"s{i}": glc.spin([2, 0, 0], site=site) for i, site in enumerate(cell.sites)}
data = {}
for y in [1, 0.5]:  # Jx = lambda, Jy = y lambda, Jz = 1/2.
    for m in range(5):
        model = glc.model(cell, spin=0.5, field=[0,0,6])
        strong = []
        for (i,j), (a,b) in sites.items():
            strong.append(model.add_exchange(a, b, [0,0], hop(1)))
            for target, t in [((i+1,j), 2), ((i,j+1), 2*y)]:
                if target in sites:
                    # A Pauli z operation reverses both weak bonds ending on the black site.
                    sign = -1 if target in string[:m] else 1
                    model.add_exchange(a, sites[target][1], [0,0], hop(sign*t))

        # The change of projector starts at order one. Its square is known through six.
        calc = glc.local_product(model, blocks=list(sites.values()), strong=strong, order=5)
        calc.add_excitations(momenta=[[0,0]], evaluate_at=0)
        calc.add_dynamical_structure_factor(probes)
        r = calc.run(threads=8)
        data[f"{y}_{m}"] = r.spectrum([[0,0]], at=0)[0]["total_tensor_series"]

outputs["strings"] = data

with open("result.json", "w") as f:
    json.dump(outputs, f, default=str, allow_nan=False)
