"""Graded Perk–Schultz chains, Eq. (2.6), J=1, zero chemical potentials."""
import glc
import json

data = {}
for n,order,delta in [(3,5,1.25),(3,7,1),(4,5,1),(5,4,1)]:
    d = range(n)
    op = {f"{i}{j}":[[int(i==a and j==b) for b in d] for a in d] for i in d for j in d}
    for even in range(n,(n-1)//2,-1):
        m = glc.model()
        s = m.add_local([[0]*n for i in d],op)
        for i in d:
            for j in d:
                sign = -1 if i>=even and j>=even else 1
                m.add_product(s,f"{i}{j}",s,f"{j}{i}",[1],sign*(delta if i==j else 1))
                if delta>1 and i!=j:
                    m.add_product(s,f"{i}{i}",s,f"{j}{j}",[1],.75 if i>j else -.75)
        c = glc.high_temperature(m,order=order)
        key = f"{even}|{n-even}" + ("a" if delta>1 else "")
        data[key] = c.run(threads=2).log_partition(per="cell").coefficients

with open("result.json","w") as f:
    json.dump(data,f,allow_nan=False)
