"""Bilayer expansion about unit rung dimers, Tables I and II."""
import glc
import json

cell = glc.unit_cell([1,0,0],[0,1,0],[0,0,2], dimension=2)
a, b = cell.add_site([0,0,0]), cell.add_site([0,0,0.25])
m = glc.model(cell, spin=0.5)
m.add_exchange(a,b,[0,0],1)
for shift in ([0,1],[1,0]):
    for site in (a,b):
        m.add_exchange(site,site,shift,1)
# The rooted response expansion has more than 100,000 translations at order eight.
spec = dict(blocks=[[a,b]], symmetry=True, order=8, limits=dict(max_clusters=500_000))
calc = glc.local_product(m, **spec)
calc.add_excitations()
r = calc.run(threads=3)
# Any triplet component suffices by spin rotation symmetry.
hops = [[x,y,[z.real for z in row]] for (i,j,(x,y,_)),row in r.hopping.items() if i==j==0]
resp = glc.local_product(m, **spec)
resp.add_static_response(glc.spin("z", weights=[1,-1]), wavevector=[0.5,0.5])
s = resp.run(threads=3)
data = dict(energy=r.energy_per_cell.coefficients,hops=hops,
            gap=r.band_branches([[0.5,0.5]]),chi=s.static_response().susceptibility.coefficients)
with open("result.json","w") as f:
    json.dump(data,f,allow_nan=False)
