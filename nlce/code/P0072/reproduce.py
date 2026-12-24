import glc, json
with open("temperatures.json") as f:
    T = json.load(f)
data = {}
for q,s,thermal in [(4,.5,False),(6,.5,False),(4,1,False),(6,1,False),(6,.5,True)]:
    key = "thermal" if thermal else f"q{q}_S{int(2*s)}"
    for n in (1,2):
        m = glc.model(glc.unit_cell([1],coordinates="fractional"))
        a = [m.add_spin(s,[i/(n*q)]) for i in range(n*q)]
        for i in range(n*q):
            m.add_exchange(a[i],a[i+1 if (i+1)%q else i+1-q],[0],1.)
        if n == 2:
            weak = [m.add_exchange(a[i],a[j],[0],1.).bond for i in (0,1) for j in (q,q+1)]
        calc = glc.nlce(m, order=1, expansion=glc.cells(), ground_state=not thermal,
                        temperatures=T if thermal else None, arithmetic="double",dense_solver="auto")
        probe = n==2 and s==.5 and not thermal
        if probe:
            calc.add_expectation("weak",glc.bond_operator(weak,[[1,0,0],[0,1,0],[0,0,1]]))
        r = calc.run(threads=1)
        w = r.expectation("weak",per="cell").at_order(1)[0] if probe else 0.
        data[key+str(n)] = [r.energy_per_cell.at_order(1), w]

with open("result.json", "w") as f:
    json.dump(data, f, allow_nan=False)
