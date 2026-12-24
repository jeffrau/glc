import math, csv, json
from fractions import Fraction

import math, csv, json
import csv
import json
from hashlib import sha256

# Verify the physical keys, multiplicities and allowances in any row order.
# Published values remain editable so discrepancies can be tested.
value_fields = set(['source'])
inventory = {
    "reference.csv": "f67f07c0a91b6906583e6b87f5b28dfb26dd4f0f9e5b2348073fb04803ae8c2e"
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
with open("result.json") as f:
    results = json.load(f)
with open("reference.csv") as f:
    points = list(csv.DictReader(f))
with open("lattices.json") as f:
    T = json.load(f)["T"]

rows = []
for p in points:
    name,obs,t = p["model"],p["observable"],float(p["x"])
    if obs=="hexagon":
        k = T[name+"_hex2"].index(t)
        single,pair = [v[k] for v in results[name+"_hex2"]]
        value = (16*single + 48*(pair-2*single))/96
    elif obs=="weight":
        a,b,*triples = [v[0] for v in results[name+"_ground"]]
        # Compare descending magnitudes within each order. Graph IDs are unspecified.
        values = [abs(b-2*a)] if p["power"]=="2" else sorted([abs(v-2*b+a) for v in triples],reverse=True)
        value = values[int(t)-1]
    else:
        k = T[name+"_tet6"].index(t)
        a = [v[k] for v in results[name+"_tet6"]]
        # The Euler start is inferred, so this trace has no grade.
        value = sum(math.comb(5,j)*math.fsum(a[:2+j]) for j in range(6))/32
    diff = value-float(p["source"])
    status = "ungraded" if not p["tolerance"] else ("match" if abs(diff)<=float(p["tolerance"]) else "mismatch")
    rows.append(dict(p,actual=value,residual=diff,status=status))
with open("comparison.csv","w",newline="") as f:
    writer = csv.DictWriter(f,fieldnames=rows[0])
    writer.writeheader()
    writer.writerows(rows)
