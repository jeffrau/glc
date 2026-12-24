"""One molecule per cell. Exchanges in kelvin and susceptibility per spin."""
import json
import glc

data = {}
for name, s, n in [("cube",1,8), ("ring",2.5,6), ("ring_nnn",2.5,6)]:
    cell = glc.unit_cell([1])
    a = [cell.add_site([0]) for _ in range(n)]
    m = glc.model(cell, spin=s)
    for i in range(n):
        j = (i+1)%6 if n==6 else 4*(i//4)+(i+1)%4
        m.add_exchange(a[i], a[j], [0], 20)
        if name == "cube" and i < 4:
            m.add_exchange(a[i], a[i+4], [0], 10)
        if name == "ring_nnn":
            m.add_exchange(a[i], a[(i+2)%6], [0], 10)
    calc = glc.high_temperature(m, order=4)
    calc.add_observable("z", glc.spin("z"))
    data["molecule_"+name] = dict(susceptibility=calc.run().susceptibility("z").coefficients)
with open("result.json","w") as f:
    json.dump(data, f)
