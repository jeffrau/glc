import math, csv, json
from fractions import Fraction

import csv
import json
from hashlib import sha256

# Verify the physical keys, multiplicities and allowances in any row order.
# Published values remain editable so discrepancies can be tested.
value_fields = set(['reference'])
inventory = {
    "figure.csv": "86658e8ca6ea29ec3cc6791403be08029f8debd3d7c53b19c41f0168c74b61ae"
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


import csv, json, math
import glc

with open("result.json") as f:
    data = json.load(f)
r = glc.Result(data)
assert data["computed_order"] == 11
g, edge = [b["branches"][0]["energy"] for b in r.band_branches([[0],[.5]])]
lower = [x+y for x,y in zip(g,edge)]
binding = {}
for name, symmetry, mult, n in [("S","symmetric",1,6),("T","antisymmetric",3,11)]:
    for level, parity, scale in [(1,"odd",1),(2,"even",10 if name=="S" else 25)]:
        a, = r.pair_bound_series([[.5]], cutoff=72*level, mesh=64,
                                  relative_parity=parity, flavor_exchange=symmetry)
        assert a["status"] == "resolved" and a["order"] >= n
        p, = [p for p in a["shells"][0]["poles"] if p["multiplicity"] == mult]
        assert p["status"]=="bound" and p["splitting_order"]==level
        binding[name+str(level),n] = [scale*(lower[j]-p["energy"][j]) for j in range(n+1)]
out = []
with open("figure.csv") as f:
    for row in csv.DictReader(f):
        x = float(row["lam"])
        c = binding[row["curve"],int(row["order"])]
        actual = 2/(1+x)*math.fsum(v*x**j for j,v in enumerate(c))
        residual = actual - float(row["reference"])
        status = "match" if abs(residual)<=float(row["tolerance"]) else "mismatch"
        out.append(dict(row,actual=actual,residual=residual,status=status))
with open("curve.csv","w",newline="") as f:
    w=csv.DictWriter(f,fieldnames=out[0])
    w.writeheader()
    w.writerows(out)
