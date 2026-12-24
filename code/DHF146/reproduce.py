"""Volborthite, J=1. The two differently oriented trimers are A and B."""
import glc
import json

data = []
# Six directions resolve the quadratic exchange polynomial. Last is Eq. (9).
for j1,jp,j2 in [(1,0,0),(0,1,0),(0,0,1),(1,1,0),(1,0,1),(0,1,1),(-.5,-.2,.2)]:
    # Lowest flip inside the d doublet, then across the d–q crossing from both sides.
    for h in (.4,1.1,1.9):
        m = glc.model(glc.unit_cell([1,0],[0,1]),field=[0,0,h])
        a = [m.add_spin(.5,[t/4,-t/4]) for t in (-1,0,1)]
        b = [m.add_spin(.5,[.5+t/4,-.5+t/4]) for t in (-1,0,1)]
        for x,y,z in (a,b):
            m.add_exchange(x,y,[0,0],1)
            m.add_exchange(y,z,[0,0],1)
            for end in (x,z):
                m.add_exchange(end,end,[1,0],j2)
        # The cell translations are u+v and v−u. B lies at u.
        for d,i in [([0,0],2),([-1,1],0)]:  # ±u
            m.add_exchange(a[i],b[i],d,j1)
            m.add_exchange(a[i],b[1],d,jp)
        for d,i in [([0,1],0),([-1,0],2)]:  # ±v
            m.add_exchange(a[i],b[i],d,j1)
            m.add_exchange(a[1],b[i],d,jp)
        calc = glc.local_product(m,blocks=[a,b],order=2 if h<1 else 1)
        calc.add_excitations()
        r = calc.run(threads=1)
        hops = [[i,j,d,[[z.real,z.imag] for z in c]] for (i,j,d),c in r.hopping.items()]
        data.append([j1,jp,j2,h,hops])

with open("result.json","w") as f:
    json.dump(data,f,allow_nan=False)
