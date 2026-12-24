import glc, json
with open("temperatures.json") as f:
    T = json.load(f)
cell = glc.unit_cell([1.5,.75**.5],[1.5,-.75**.5],coordinates="fractional")
m = glc.model(cell)
a, b = m.add_spin(.5,[0,0]), m.add_spin(.5,[-1/3,-1/3])
for axis, shift in enumerate(([1,0],[0,1],[0,0])):
    tensor = [[-.564,0,0],[0,-.564,0],[0,0,-.564]]
    tensor[axis][axis] -= 1
    j,k = (axis+1)%3,(axis+2)%3
    tensor[j][k] = tensor[k][j] = .92
    m.add_exchange(a,b,shift,tensor)
c = glc.nlce(m, order=10, temperatures=T, expansion=glc.sites(), arithmetic="double")
r = c.run(threads=2)
data = [[s.at_order(n) for n in range(1,11)] for s in (r.energy,r.heat_capacity())]

with open("result.json", "w") as f:
    json.dump(data, f, allow_nan=False)
