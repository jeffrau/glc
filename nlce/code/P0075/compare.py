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
    "reference.csv": "95c822204764c8df1563ea0e79a57edd026450d7d0d3a5c53c5961865952d7e6"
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
with open("fields.json") as f:
    curves = json.load(f)

def magnetization(name, t):
    p = curves[name]
    j = p["T_K"].index(t)
    return [x[j] * (9.65*.05788381806) / p["h_T"] for x in results[name]]

def mean(p):
    a = magnetization(p["model"],float(p["x"]))
    return math.fsum(a[:4]) + a[4]/2

rows = []
for name in curves:
    group = sorted((r for r in points if r["model"]==name), key=lambda r: float(r["x"]))
    # A common fitted multiplier must work over the entire trace.
    lows = [(float(r["source"])-float(r["resolution"]))/mean(r) for r in group]
    highs = [(float(r["source"])+float(r["resolution"]))/mean(r) for r in group]
    print(name,max(.5,max(lows)),min(1.5,min(highs)))
    anchor = group[0]
    s,w = float(anchor["source"]),float(anchor["resolution"])
    for p in group[1:]:
        y,d = float(p["source"]),float(p["resolution"])
        x = mean(p)/mean(anchor)
        p.update(source=y/s,resolution=max((y+d)/(s-w)-y/s,y/s-(y-d)/(s+w)))
        rows.append(dict(p,actual=x,residual=x-y/s,status="ungraded"))
with open("comparison.csv","w",newline="") as f:
    writer = csv.DictWriter(f,fieldnames=rows[0])
    writer.writeheader()
    writer.writerows(rows)
