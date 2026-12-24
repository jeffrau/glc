"""Uniform and alternating rung ladders. Energies in units of the even-rung exchange."""
import json
import glc

# Table VI, then the two one-triplet expansions from Table VII.
cases = [(1, 17, False)] + [(k/10, 16, False) for k in range(11,16)]
cases += [(1, 13, True), (1.2, 13, True)]
data = []
for y,order,hopping in cases:
    n = 1 if y==1 else 2  # One or two rungs in the periodic cell.
    cell = glc.unit_cell([1])
    rungs = [[cell.add_site([i/n]) for leg in range(2)] for i in range(n)]
    model = glc.model(cell,spin=0.5)
    for i,(a,b) in enumerate(rungs):
        model.add_exchange(a,b,[0],1 if i==0 else y)
        for u,v in zip((a,b),rungs[(i+1)%n]):
            model.add_exchange(u,v,[(i+1)//n],1)
    # Sparse waves reduce storage for virtual triplets on the longer ladders.
    calc = glc.local_product(model,blocks=rungs,order=order,wave_storage="sparse" if hopping else None)
    if hopping:
        calc.add_excitations()
    print(f"y={y}, order {order}, {'hopping' if hopping else 'energy'}", flush=True)
    r = calc.run(threads=1)
    data.append(r.to_dict())

with open("result.json", "w") as f:
    json.dump(data,f,allow_nan=False)
