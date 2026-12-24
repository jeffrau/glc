import glc, json
with open("temperatures.json") as f:
    T = json.load(f)
cell = glc.unit_cell([1,1], [-1,1], coordinates="fractional")
m = glc.model(cell)
a, b = m.add_spin(.5,[0,0]), m.add_spin(.5,[.5,.5])
for d in ([0,0], [0,-1], [-1,0], [-1,-1]):
    m.add_exchange(a,b,d,.5)
m.add_exchange(a,a,[1,0],1.)
m.add_exchange(b,b,[0,1],1.)
square = [a, b.at([0,-1]), a.at([1,0]), b]
calc = glc.nlce(m, order=5, expansion=glc.units([square]), temperatures=T,
                arithmetic="double", dense_solver="auto", symmetry=True)
r = calc.run(threads=2)
print([[sum(b["count"] for b in o[k]) for k in ("mkl_blocks","dense_blocks")] for o in r.plan.orders])
data = {k: [s.at_order(n) for n in (3,4,5)] for k,s in
        [("energy",r.energy), ("heat",r.heat_capacity()), ("entropy",r.entropy())]}

with open("result.json", "w") as f:
    json.dump(data, f, allow_nan=False)
