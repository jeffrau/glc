import glc, json

# Singlet and spin-one triplet. The ladder matrices include 1/√2.
z = [[0,0,0,0], [0,1,0,0], [0,0,0,0], [0,0,0,-1]]
up = [[0,0,0,0], [0,0,1,0], [0,0,0,1], [0,0,0,0]]
down = [list(row) for row in zip(*up)]
with open("parameters.json") as f:
    grids = json.load(f)
data = {}
for gap, T in grids.items():
    d = float(gap)
    m = glc.model(glc.unit_cell([1,0], [0,1]))
    h = [[0,0,0,0], [0,d,0,0], [0,0,d,0], [0,0,0,d]]
    a = m.add_local(h, {"z":z, "+":up, "-":down}, [0,0], physical_spins=1)
    for left, right in [("z","z"), ("+","-"), ("-","+")]:
        m.add_product(glc.neighbours(m.cell), left, right)
    c = glc.nlce(m, order=6, expansion=glc.bonds(), temperatures=T, arithmetic="double", dense_solver="auto")
    c.add_observable("z", glc.operator(a, "z"))
    c.add_covariances(momenta=[[.5,.5]])
    r = c.run(threads=2)
    print(gap, len(T), r.plan.orders[-1]["mkl_blocks"], flush=True)
    for n in [5, 6]:
        data[gap+"_"+str(n)] = dict(T=T, C=r.heat_capacity().at_order(n), S=r.entropy().at_order(n),
            chi=r.susceptibility("z").at_order(n), Szz=r.variance("z", momentum=[.5,.5]).at_order(n))

with open("result.json", "w") as f:
    json.dump(data, f, allow_nan=False)
