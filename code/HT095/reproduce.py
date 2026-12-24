"""Staggered antiferromagnetic response, Rushbrooke and Wood, p. 414."""
import glc
import json

# A and B are the two Néel sublattices. Use an FCC translation cell for simple cubic.
sc = glc.unit_cell([0,1,1],[1,0,1],[1,1,0])
bcc = glc.unit_cell([1,0,0],[0,1,0],[0,0,1])
data = {}
for name,cell,offset in [("sc",sc,[1,0,0]),("bcc",bcc,[.5,.5,.5])]:
    cell.add_site([0,0,0])
    cell.add_site(offset)
    for spin in (.5,1):
        m = glc.model(cell,spin=spin)
        m.add_exchange(glc.neighbours(cell),2)
        c = glc.high_temperature(m,algorithm="abstract_graphs",order=8)  # two extra field insertions
        c.add_observable("N",glc.spin("z", weights=[1,-1]))
        data[f"{name},{spin}"] = c.run(threads=1).susceptibility("N").coefficients

with open("result.json","w") as f:
    json.dump(data,f,allow_nan=False)
