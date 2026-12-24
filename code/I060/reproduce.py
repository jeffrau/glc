"""Easy-plane triangular antiferromagnet, Table I."""
import json
from math import sqrt
import glc

cell = glc.unit_cell([1,0,0],[.5,sqrt(3)/2,0],[0,0,3],dimension=2)
a = cell.add_site([0,0])
data = {}
for alpha in [0,.4,.6,.8,1]:
    model = glc.model(cell, spin=0.5)
    # Orient all links for a +120° turn. Local z follows the moment and y is out of plane.
    s = sqrt(3)/2
    for offset in ([1,0],[-1,1],[0,-1]):
        model.add_exchange(a,a,offset,[[-.5,0,-s],[0,alpha,0],[s,0,-.5]])
    # Frustrated triangular supports exceed the default cluster count.
    calc = glc.ising(model, axes=[[0,0,1]], order=11, algorithm="sites",
                     symmetry=True, limits=dict(max_clusters=6_000_000))
    calc.add_observable("moment", glc.spin("z"))
    data[alpha] = calc.run(threads=5).to_dict()

with open("result.json", "w") as f:
    json.dump(data, f, allow_nan=False)
