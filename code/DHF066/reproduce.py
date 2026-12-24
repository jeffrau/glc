"""Square-lattice dimers in the two arrangements of Fig. 1."""
import glc
import json

data = {}
for name,shift,n in [("A",0,6),("B",1,5)]:
    # B offsets each successive row by a single lattice spacing.
    cell = glc.unit_cell([2,0],[shift,1],coordinates="fractional")
    a,b = cell.add_site([0,0]),cell.add_site([.5,0])
    m = glc.model(cell,spin=.5)
    m.add_exchange(glc.neighbours(cell),1)
    # The physical (π,π) wavevector in units of reciprocal cell vectors.
    q = [1,(1+shift)/2]
    calc = glc.local_product(m,blocks=[[a,b]],order=n,symmetry=True)
    calc.add_static_structure_factor({"z":glc.spin("z")},momenta=[q])
    r = calc.run(threads=3)

    # A static field takes the intradimer signs explicitly.
    field = glc.local_product(m,blocks=[[a,b]],order=n,symmetry=True)
    field.add_static_response(glc.spin("z", weights=[1,-1]),wavevector=q)
    data[name] = [r.energy.coefficients,
                  r.variance("z",momentum=q).coefficients,
                  r.correlation_length_squared("z",momentum=q).coefficients,
                  field.run(threads=3).static_response().susceptibility.coefficients]

with open("result.json","w") as f:
    json.dump(data,f,allow_nan=False)
