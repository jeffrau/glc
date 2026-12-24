import glc, json

def model(kind, g):
    axes = [[1,0],[0,1]] if kind == "square" else [[1]]
    m = glc.model(glc.unit_cell(*axes), field=[2*g,0,0])
    a = m.add_spin(.5, [0,0])
    zz = [[0,0,0],[0,0,0],[0,0,-4]]
    for step in axes:
        m.add_exchange(a, a, step, zz)
    if kind == "ladder":
        b = m.add_spin(.5, [0,1])
        m.add_exchange(a, b, [0], zz)
        m.add_exchange(b, b, [1], zz)
    return m

jobs = {
    "chain18": ("chain", 1, "z", 18),
    "F2b": ('chain', 1, 'z', 16),
    "F5a": ('square', 1, 'x', 10),
    "F5b": ('square', 1, 'z', 10),
    "F9a": ('chain', 0.5, 'x', 15),
    "F9b": ('ladder', 0.5, 'x', 8),
    "F9c": ('square', 0.3044, 'x', 9),
}
with open("times.json") as f:
    grids = json.load(f)
data = {}
for name, (kind, g, axis, n) in jobs.items():
    initial = glc.spin_product([1,0,0] if axis == "x" else [0,0,1])
    calc = glc.quench_nlce(model(kind, g), initial=initial, times=grids[name],
                           order=n, expansion=glc.rectangles(), solver="krylov")
    calc.add_expectation("X", glc.spin([2,0,0]))
    r = calc.run(threads=1)
    x = r.expectation("X")
    data[name] = dict(order=r.orders, times=r.times, X=x.values, increments=x.increments)

with open("result.json", "w") as f:
    json.dump(data, f, allow_nan=False)
