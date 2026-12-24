"""Rung-singlet ladder with first and second neighbours along both legs."""
import glc
import json

data = []
# The small ±j₂ runs isolate the linear frustration shift of the triplet pair.
rays = [(1,0),(0,1),(1,1),(.5,.25)]
rays += [(1,d) for d in (-1/128,1/128,-1/256,1/256,-1/512,1/512)]
for j1,j2 in rays:
    m = glc.model()
    a,b = m.add_spin(.5,[0]),m.add_spin(.5,[0])
    m.add_exchange(a,b,[0],1)
    for s in (a,b):
        m.add_exchange(s,s,[1],j1)
        m.add_exchange(s,s,[2],j2)
    calc = glc.local_product(m,blocks=[[a,b]],order=2)
    pair = j1==1 and abs(j2)<.01
    if pair:
        calc.add_two_particle()
    else:
        calc.add_excitations()
    if j1==1 and j2==0:
        # Eq. (7) uses half the rung moment. Retain the full moment as a normalization check.
        calc.add_dynamical_structure_factor({"half":glc.spin("z", weights=[.5,.5]),
                                             "full":glc.spin("z")})
    r = calc.run(threads=1)
    poles = r.pair_bound_series([[.5]],cutoff=16,mesh=32,flavor_exchange="antisymmetric") if pair else []
    data.append([j1,j2,r.energy_per_cell.coefficients,r.band_branches([[i/16] for i in range(9)]),poles])

with open("result.json","w") as f:
    json.dump(data,f,allow_nan=False)
