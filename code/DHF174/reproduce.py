"""Octahedral chain, square plaquettes coupled by a monomer, J₂=1."""
import glc
import json

data = []
for key in [(.25,.25,.25,.25),(.2,.3,.2,.3),(.375,.125,.375,.125)]:
    j1,j3,j4,j5 = key
    m = glc.model(field=[0,0,4])
    a,b,c,d,t = [m.add_spin(.5,[i/5]) for i in range(5)]
    square = [a,b,c,d]
    strong = [m.add_exchange(square[i-1],s,[0],1) for i,s in enumerate(square)]
    for s,right,left in zip(square,[j5,j1,j3,j4],[j3,j4,j5,j1]):
        m.add_exchange(s,t,[0],right)
        m.add_exchange(t,s,[1],left)
    calc = glc.local_product(m,blocks=[square+[t]],strong=strong,order=2)
    calc.add_excitations()
    q = [[i/8] for i in range(5)]
    series = calc.run(threads=1).band_branches(q)
    # Independent check using the full five-band high-field spectrum.
    controls = []
    for x in (.02,-.02,.01,-.01):
        h = glc.model(field=[0,0,4])
        ring = [h.add_spin(.5,[i/5]) for i in range(4)]
        t = h.add_spin(.5,[.8])
        for i,s in enumerate(ring):
            h.add_exchange(ring[i-1],s,[0],1)
            h.add_exchange(s,t,[0],x*[j5,j1,j3,j4][i])
            h.add_exchange(t,s,[1],x*[j3,j4,j5,j1][i])
        full = glc.high_field(h,order=1)  # Isotropic exchange conserves spin-flip number.
        full.add_excitations()
        controls.append(full.run(threads=1).band_branches(q))
    data.append([key,series,controls])

with open("result.json","w") as f:
    json.dump(data,f,allow_nan=False)
