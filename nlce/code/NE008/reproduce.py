import glc, json

cell = glc.unit_cell([1,0],[0,1])
a = cell.add_site([0,0])
m = glc.model(cell, spin=.5)
for d in ([1,0], [0,1]):
    m.add_exchange(a, a, d, [[-4,0,0],[0,-4,0],[0,0,-.6]])

jobs = {'clean': 6, 'sizes': 7, 'sites': 10}
data = {}
for name, n in jobs.items():
    site = name == "sites"
    expansion = glc.sites() if site else glc.rectangles(ordering="arithmetic")
    times = [i/100 for i in range(38)] if name == "clean" else [.25]
    calc = glc.quench_nlce(m, initial=glc.spin_product([1,0,0]), times=times, order=n,
                           expansion=expansion, solver="krylov", limits={"max_clusters":4000000},
                           tolerance=1e-15 if site else 1e-12, krylov_dimension=32)
    calc.add_expectation("X", glc.spin([2,0,0]))
    r = calc.run(threads=1)
    x = r.expectation("X")
    data[name] = dict(order=r.orders, times=r.times, X=x.values, increments=x.increments)

with open("result.json", "w") as f:
    json.dump(data, f, allow_nan=False)
