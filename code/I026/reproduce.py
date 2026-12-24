import json
import glc

cell = glc.unit_cell([1,0],[0,1])
cell.add_site([0,0])
# The ordered, transverse and normal directions x,y,z map to z,x,y.
m = glc.model(cell,spin=.5)
m.add_exchange(glc.neighbours(cell),[[-1,0,0],[0,0,0],[0,0,-1]])
def series(n):
    return glc.ising(m,axes=[[0,0,1]],order=n,algorithm="sites",symmetry=True,
                     limits={"max_clusters":2_000_000})

c = series(12)
c.add_observable("M",glc.spin("z"))
r = c.run(threads=4)
row = dict(energy=r.energy.coefficients,moment=r.expectation("M").coefficients)
for key,axis,n in [("xx","z",10),("yy","x",11),("zz","y",11)]:
    c = series(n)
    c.add_static_response(glc.spin(axis))
    row[key] = c.run(threads=4).static_response().susceptibility.coefficients
c = series(10)
c.add_excitations()
row["gap"] = c.run(threads=4).band_series([0,0]).coefficients
with open("result.json","w") as f:
    json.dump({"square":row},f,allow_nan=False)
