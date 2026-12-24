import json
import glc
sc = glc.unit_cell([1,0,0],[0,1,0],[0,0,1])
bcc = glc.unit_cell([-1,1,1],[1,-1,1],[1,1,-1])
fcc = glc.unit_cell([0,1,1],[1,0,1],[1,1,0])
for cell in (sc,bcc,fcc):
    cell.add_site([0,0,0])

# Model, lattice, spin, XY, energy and moment order, gap order, field orders
models = [
    ("sc_xy",sc,0.5,True,10,9,{'parallel': 8, 'transverse': 9, 'normal': 9}),
    ("sc_half",sc,0.5,False,10,8,{'parallel': 10, 'transverse': 9}),
    ("sc_one",sc,1,False,10,8,{'parallel': 8, 'transverse': 9}),
    ("bcc_xy",bcc,0.5,True,8,8,{'parallel': 8, 'transverse': 8, 'normal': 8}),
    ("bcc_half",bcc,0.5,False,8,8,{'parallel': 8, 'transverse': 8}),
    ("bcc_one",bcc,1,False,8,8,{'parallel': 8, 'transverse': 8}),
    ("fcc_xy",fcc,0.5,True,9,7,{'parallel': 7, 'transverse': 7, 'normal': 7}),
]
axis = {"parallel":"z","transverse":"x","normal":"y"}
abstract = [('fcc_xy', 'energy')]
data = {}
for name,cell,spin,xy,ground,gap,fields in models:
    m = glc.model(cell,spin=spin)
    # Rotate the B sublattice by π about x. The staggered field becomes uniform.
    J = [[1,0,0],[0,-1,0],[0,0,-1]] 
    # For XY relabel the physical x,y,z components as z,x,y.
    if xy:
        J = [[-1,0,0],[0,0,0],[0,0,-1]]
    m.add_exchange(glc.neighbours(cell),J)
    axes = [[0,0,1]]
    def series(n,key):
        use = (name,key) in abstract
        return glc.ising(m,axes=axes,order=n,algorithm="abstract_graphs" if use else "sites",
                         symmetry=not use,limits={"max_clusters":2_000_000})
    row = data[name] = {}
    c = series(ground,"energy")
    c.add_observable("M",glc.spin("z"))
    r = c.run(threads=4)
    row["energy"] = r.energy.coefficients
    row["moment"] = r.expectation("M").coefficients
    for key,n in fields.items():
        c = series(n,key)
        c.add_static_response(glc.spin(axis[key]))
        row[key] = c.run(threads=4).static_response().susceptibility.coefficients
    c = series(gap,"gap")
    c.add_excitations()
    r = c.run(threads=4)
    row["gap"] = r.band_series([0, 0, 0]).coefficients
with open("result.json","w") as f:
    json.dump(data,f,allow_nan=False)
