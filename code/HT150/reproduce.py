"""Second and fourth normalized frequency moments at infinite temperature."""
import glc
import json
from itertools import combinations_with_replacement

data = {}
for name,cell in [("sc",glc.unit_cell([1,0,0],[0,1,0],[0,0,1])),
                  ("bcc",glc.unit_cell([-1,1,1],[1,-1,1],[1,1,-1]))]:
    cell.add_site([0,0,0])
    for s in (.5,1,2.5):
        m = glc.model(cell,spin=s)
        m.add_exchange(glc.neighbours(cell),-1)
        c = glc.frequency_moments(m,order=4)
        c.add_observable("z",glc.spin("z"))
        r = c.run(threads=1)
        for i,j,k in combinations_with_replacement(range(3),3):
            q = [i/4,j/4,k/4]  # Reciprocal primitive coordinates
            v = r.frequency_moments("z",momentum=q)
            data[f"{name},{s},{i}{j}{k}"] = [(x/v[0]).real for x in v[2::2]]

with open("result.json","w") as f:
    json.dump(data,f,allow_nan=False)
