"""Hermele, Fisher and Balents, Eq. (6). Pyrochlore spin ice at Jz = 1."""
import json
import glc

# FCC translations u, v, w. The enlarged cell uses u+v, 2u-v, w.
cell = glc.unit_cell([.5,.5,1], [-.5,1,.5], [.5,.5,0])
corners = [(1,1,1), (1,-1,-1), (-1,1,-1), (-1,-1,1)]
sites = [cell.add_site([x/8, k/2+y/8, k/2+z/8]) for k in range(3) for x,y,z in corners]
states = {"uniform": [1,1,-1,-1]*3,  # No alternating hexagons.
          "kagome": [1,-1,-1,1, 1,-1,1,-1, 1,1,-1,-1]}  # Two per cell.
data = {}
for name, signs in states.items():
    for h in [0, "1/1000000", "1/10000000000", "1/100000000000000"]:
        model = glc.model(cell, spin=0.5, field=[0,0,h])
        for s, sign in zip(sites, signs):
            model.set_g(s, sign)  # A weak local field selects this ice configuration.
        model.add_exchange(glc.neighbours(cell), 1)  # Jperp = lambda.
        # The third-order ring amplitude enters the pinned energy squared at order six.
        calc = glc.ising(model, axes=[[0,0,s] for s in signs], order=6 if h else 3,
                         algorithm="sites", arithmetic="rational")
        r = calc.run(threads=4)
        data[f"{name}_{h}"] = r.energy_per_cell.coefficients

with open("result.json","w") as f:
    json.dump(data,f,default=str)
