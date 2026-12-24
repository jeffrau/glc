import json
import glc

cell = glc.unit_cell([1,0],[0,1])
cell.add_site([0,0])

# A π rotation about x on sublattice B maps the staggered z field to a uniform field.
data = {}
for name,spin,n in [("square_half",.5,14),("square_one",1,12)]:
    m = glc.model(cell,spin=spin)
    m.add_exchange(glc.neighbours(cell),[[1,0,0],[0,-1,0],[0,0,-1]])
    def series(order):
        return glc.ising(m,axes=[[0,0,1]],order=order,algorithm="sites",symmetry=True,
                         limits={"max_clusters":2_000_000})
    c = series(n)
    c.add_observable("M",glc.spin("z"))
    r = c.run(threads=4)
    row = data[name] = dict(energy=r.energy.coefficients,moment=r.expectation("M").coefficients)
    for key,axis in [("parallel","z"),("perpendicular","x")]:
        c = series(n-2)
        c.add_static_response(glc.spin(axis))
        row[key] = c.run(threads=4).static_response().susceptibility.coefficients
    c = series(10)
    c.add_excitations()
    row["mass"] = c.run(threads=4).band_series([0,0]).coefficients
with open("result.json","w") as f:
    json.dump(data,f,allow_nan=False)
