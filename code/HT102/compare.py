import math, csv, json
from fractions import Fraction

import csv
import json
from hashlib import sha256

# Verify the physical keys, multiplicities and allowances in any row order.
# Published values remain editable so discrepancies can be tested.
value_fields = set(['source'])
inventory = {
    "reference.csv": "221afd6f8560eb254c6caac49d5ed3d3a2cdc2e6dccec8f536bc5cdcb9d866b8"
}
for filename, digest in inventory.items():
    with open(filename, newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        rows = list(reader)
    if not rows or len(reader.fieldnames) != len(set(reader.fieldnames)):
        raise ValueError(f"Missing rows or duplicate columns in {filename}")
    if any(None in r or None in r.values() or any(not r[k].strip() for k in r.keys() & value_fields)
           for r in rows):
        raise ValueError(f"Incomplete reference in {filename}")
    keys = sorted(sorted((k, v) for k, v in row.items() if k not in value_fields) for row in rows)
    if sha256(json.dumps(keys).encode()).hexdigest() != digest:
        raise ValueError(f"Changed reference keys or allowances in {filename}")


"""Table I and Eq. (26), specialized to the Ising interaction, K = J/(2kT).
Published occurrence factors give log cosh K per edge and K^4 per square.
In the reduced response each open path contributes (tanh K)^length through K^3.
Compare those predictions with GLC cluster weights by site count.
"""
import json, csv
from itertools import product
from fractions import Fraction as F

with open("result.json") as f:
    data = json.load(f)

def coefficient(name, obs, n):
    e, chi = data[name]
    return -F(e[n-1])/n if obs == "logZ" else F(chi[n+1])

def multiplicities(vectors):
    # Independently count four-edge cycles with the first vertex fixed.
    count = 0
    for a,b,c in product(vectors,repeat=3):
        mid = tuple(x+y for x,y in zip(a,b))
        end = tuple(x+y for x,y in zip(mid,c))
        count += any(mid) and end != a and end in vectors
    z, squares = len(vectors), F(count,8)
    return z//2, z*(z-1)//2, z*(z-1)**2//2-4*squares, z*(z-1)*(z-2)//6, squares

values = {}
for name, dim in [("chain",1), ("square",2), ("sc",3), ("bcc",3)]:
    v = [x for x in product((-1,0,1), repeat=dim) if
         sum(map(abs,x)) == (3 if name == "bcc" else 1)]
    b,a,p,s,r = multiplicities(v)
    for obs, order in [("logZ",2),("logZ",4),("chi",1),("chi",2),("chi",3)]:
        # Extensive induced-cluster weights after subtracting every proper connected subset.
        bond, angle, path, star, ring = [n*coefficient(k,obs,order) for k,n in
            zip(("bond","angle","path","star","ring"),(2,3,4,4,4))]
        angle -= 2*bond
        path -= 3*bond + 2*angle
        star -= 3*bond + 3*angle
        ring -= 4*bond + 4*angle
        powers = [b*bond, a*angle, p*path+s*star+r*ring]
        assert sum(powers) == coefficient(name,obs,order)
        for k,x in enumerate(powers,2):
            values[f"{name},{k}",obs,order] = x
with open("reference.csv") as f:
    rows = list(csv.DictReader(f))
for row in rows:
    x = values.pop((row["model"],row["observable"],int(row["power"])))
    delta = x - F(row["source"])
    row.update(actual=x,residual=delta,status="mismatch" if delta else "match")
assert not any(values.values())
with open("comparison.csv","w",newline="") as f:
    writer = csv.DictWriter(f,fieldnames=rows[0])
    writer.writeheader()
    writer.writerows(rows)
