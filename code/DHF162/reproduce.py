"""Second-order transverse exchange across the central vertical dimer (J=1)."""
import glc
import json
from math import hypot

data = []
for j in (.25,.5,.7):  # Longitudinal J′. The perturbation is J′xx.
    for left,right in ((0,0),(0,1),(1,0),(1,1)):
        # Outer vertical projections are fixed during a two-vertex return.
        h = (1+j+3*hypot(1,j))/4 if left+right else 1
        for high in ([False,True] if left*right else [False]):
            if high:
                h = 1+j+.1  # Saturated side. Isolate the mobile horizontal singlet.
            m = glc.model()
            a,b,c,d,e,f = [m.add_spin(.5,[i/6],field=[0,0,h-j*z])
                           for i,z in enumerate([left,0,0,0,0,right])]
            # The vertical spin is conserved. A weaker vertical exchange lifts the
            # spectator singlet without shifting any gaps inside its triplet sector.
            m.add_exchange(c,d,[0],.5)
            m.add_exchange(a,b,[0],1)
            m.add_exchange(e,f,[0],1)
            ref = {}
            for s in (c,d):
                for t in (b,e):
                    bond = m.add_exchange(s,t,[0],[[1,0,0],[0,1,0],[0,0,j]])
                    ref[bond] = [[0,0,0],[0,0,0],[0,0,j]]
            calc = glc.local_product(m,blocks=[[a,b,c,d,e,f]],reference_exchanges=ref,order=2)
            if high:
                calc.add_excitations()
            r = calc.run(threads=1)
            data.append([j,left,right,h,r.energy_per_cell.coefficients,r.band_branches([[0]]) if high else []])

# Appendix G starts from isolated dimers with each vertical pair in its spin-one sector.
points = [[0], [.25], [.5]]
results = []
for h in (.72, .82, 1.23, 1.36):
    m = glc.model(field=[0, 0, h])
    a, b = [m.add_spin(.5, [z]) for z in (0, .25)]
    v = m.add_spin(1, [.5])
    ab = m.add_exchange(a, b, [0], 1)
    m.add_exchange(b, v, [0], 1)
    m.add_exchange(v, a, [1], 1)
    calc = glc.local_product(m, blocks=[[a, b, v]], strong=[ab], order=2)
    calc.add_excitations()
    result = calc.run(threads=1)
    results.append([h, result.energy_per_cell.coefficients, result.band_branches(points)])

with open("result.json", "w") as f:
    json.dump({"base": data, "dimer": results}, f, allow_nan=False)
