"""Pfeuty and Elliott II. Low-field magnetization, high-field G and dispersion."""
import glc
import json

data = {}
for d in (1,2,3):
    q = 2*d
    cell = glc.unit_cell(*[[int(i==j) for j in range(d)] for i in range(d)])
    cell.add_site([0]*d)
    # Γ = 1 and J = 2/q put both expansion variables at one.
    m = glc.model(cell,spin=.5,field=[1,0,0])
    m.add_exchange(glc.neighbours(cell),[[0,0,0],[0,0,0],[0,0,-2/q]])
    z = glc.spin("z")
    ordered = glc.ising(m,axes=[[0,0,1]],order=6,algorithm="sites")
    ordered.add_observable("M",z)
    moment = ordered.run(threads=1).expectation("M")

    high = glc.high_field(m,order=4)
    high.add_static_structure_factor({"z":z})
    high.add_excitations()
    r = high.run(threads=1)
    G = r.variance("z",momentum=[0]*d)
    # Sweep the diagonal so that γ(k) = cos(2πk).
    bands = [r.band_series([i/6]*d).coefficients for i in range(4)]
    data[d] = [moment.coefficients,G.coefficients,bands]

with open("result.json","w") as f:
    json.dump(data,f,allow_nan=False)
