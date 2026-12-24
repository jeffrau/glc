"""Marked sixth moments on two and three bonds, including independent bond dilution."""
from itertools import product
import glc
import json

data = {}
for s, (a, b), n in product((.5, 1, 1.5), [(0,1), (1,0), (1,1), (2,1), (-1,1)], (2,3)):
    if not a:
        continue
    # A missing link disconnects the two endpoints and contributes zero.
    choices = [(a,b), (a,0), (0,b)] if a == 2 else [(a,b)]
    for bonds in product(choices, repeat=n):
        model = glc.model()
        sites = [model.add_spin(s) for _ in range(n+1)]
        for j, (x,z) in enumerate(bonds):
            model.add_exchange(sites[j], sites[j+1], [0], [[-x,0,0],[0,-x,0],[0,0,-z]])
        calc = glc.frequency_moments(model, order=6)
        for axis in ("x","z"):
            for end in (0,n):
                calc.add_observable(axis+str(end), glc.spin(axis, site=sites[end]))
        r = calc.run(threads=1)
        for axis, end in product(("x","z"), (n,)):
            moment = r.frequency_correlation(axis+"0", axis+str(end), [0])[6].real
            data.setdefault(f"{s},{a},{b},{axis},{end}", []).append([bonds,moment])

with open("result.json","w") as f:
    json.dump(data, f, allow_nan=False)
