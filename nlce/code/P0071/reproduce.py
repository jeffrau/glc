import glc, json

with open("parameters.json") as f:
    jobs = json.load(f)
data = {}
for name, (J, g, T) in jobs.items():
    h = 7*g*9.2740100783e-24/1.380649e-23
    cell = glc.unit_cell([1, 0], [.5, 3**.5/2], coordinates="fractional")
    m = glc.model(cell, field=[0, 0, h])
    a = m.add_spin(.5, [0, 0])
    for shift in ([1, 0], [0, 1], [-1, 1]):
        m.add_exchange(a, a, shift, J)
    c = glc.nlce(m, expansion=glc.sites(), order=2, temperatures=T, symmetry=True)
    c.add_expectation("z", glc.spin("z"))
    z = c.run(threads=1).expectation("z", per="site")
    data[name] = [T, z.at_order(1), z.at_order(2), J, g, h]

with open("result.json", "w") as f:
    json.dump(data, f, allow_nan=False)
