"""Anisotropic ladder. Unit rung exchange and opposite DM signs on the legs."""
import glc
import json

# Four values resolve A³. Leg exchange through third order is even in B.
grid = [(a,b,0) for a in (0,1,-1,2) for b in (0,1)]
grid += [(0,0,c) for c in (1,-1,2)] + [(.25,-.5,0)]
j,d = 3.55,1.44  # Fitted exchanges in kelvin, Eq. (12).
t = j-d*d/(4*j)
grid.append((d*d/(2*j*t),d/t,0))
data = []
for A,B,C in grid:
    # The field labels Sz without changing the exchange series. Retain all triplets.
    m = glc.model(field=[0,0,.125])
    a,b = m.add_spin(.5,[0]),m.add_spin(.5,[.5])
    rung = m.add_exchange(a,b,[0],[[1,0,0],[0,1,0],[0,0,1+C]])
    for site,d in [(a,-B),(b,B)]:
        m.add_exchange(site,site,[1],[[1,d,0],[-d,1,0],[0,0,1+A]])
    # Only the isotropic part of the rung is in H₀.
    calc = glc.local_product(m,blocks=[[a,b]],reference_exchanges={rung:1},order=3)
    calc.add_excitations(levels="all")
    r = calc.run(threads=1)
    data.append([A,B,C,r.band_branches([[i/8] for i in range(5)])])

with open("result.json","w") as f:
    json.dump(data,f,allow_nan=False)
