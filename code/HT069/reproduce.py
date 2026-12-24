"""Tetragonal exchange anisotropy in a transverse field. Heat and differential response."""
import glc
import json

data = {}
cell = glc.unit_cell([1,0,0],[0,1,0],[0,0,1])
cell.add_site([0,0,0])
for spin in (.5,1,1.5):
    for k in (0,.5,1):
        for h in (0,.5,1):
            m = glc.model(cell,spin=spin,field=[2*h,0,0])
            m.add_exchange(glc.neighbours(cell),[[-2,0,0],[0,-2,0],[0,0,-2*(1+k)]])
            c = glc.high_temperature(m,order=5,symmetry=True)
            c.add_observable("x",glc.spin("x"))
            c.add_observable("z",glc.spin("z"))
            v = c.run(threads=1)
            data[f"{spin},{k},{h}"] = [v.energy.coefficients,
                v.susceptibility("x").coefficients,v.susceptibility("z").coefficients]
            if spin==.5:  # Independent rational check after interchanging x and z.
                q = glc.model(cell,spin=.5,field=[0,0,int(2*h)])
                q.add_exchange(glc.neighbours(cell),[[int(-2*(1+k)),0,0],[0,-2,0],[0,0,-2]])
                t = glc.high_temperature(q,order=5,arithmetic="rational")
                t.add_observable("along",glc.spin("z"))
                data[f"control,{k},{h}"] = t.run(threads=1).to_dict()["series"]

with open("result.json","w") as f:
    json.dump(data,f,allow_nan=False)
