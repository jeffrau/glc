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
    "reference.csv": "2f9b3716a82520c7d9e0234f2bbece99e910829003c661714858470056b59e99"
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
    return [x[j] * (6.02214076e23*9.2740100783e-21/1e4) / p["h_T"] for x in results[name]]

def euler(a,k):
    m = len(a)-k
    return math.fsum(math.comb(m,j)*math.fsum(a[:k+j]) for j in range(m+1))/2**m

rows = []
for p in points:
    a = magnetization(p["model"],float(p["x"]))
    x = euler(a,1)
    rows.append(dict(p,actual=x,residual=x-float(p["source"]),bare=math.fsum(a),
                     euler0=euler(a,0),euler2=euler(a,2),euler3=euler(a,3),euler4=euler(a,4),status="ungraded"))
with open("comparison.csv","w",newline="") as f:
    writer = csv.DictWriter(f,fieldnames=rows[0])
    writer.writeheader()
    writer.writerows(rows)
