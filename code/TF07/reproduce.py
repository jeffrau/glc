"""Ordered and high-field series for the critical-point estimates."""
import glc
import json

data = {}
for d in (1,2,3):
    cell = glc.unit_cell(*[[int(i==j) for i in range(d)] for j in range(d)])
    cell.add_site([0]*d)
    # J(0) = 2d J = 1 and Γ = 1 in the two complementary expansions.
    m = glc.model(cell,spin=.5,field=[1,0,0])
    m.add_exchange(glc.neighbours(cell),[[0,0,0],[0,0,0],[0,0,-1/(2*d)]])
    z = glc.spin("z")
    c = glc.ising(m,axes=[[0,0,1]],order=6,algorithm="sites",symmetry=True)
    c.add_observable("M",z)
    g = glc.high_field(m,order=4)
    g.add_static_structure_factor({"z":z})
    g.add_excitations()
    r = g.run(threads=1)
    data[d] = [c.run(threads=1).expectation("M").coefficients,
               r.variance("z",momentum=[0]*d).coefficients,r.band_series([0]*d).coefficients]

with open("result.json","w") as f:
    json.dump(data,f,allow_nan=False)
