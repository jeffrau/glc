import csv
import json
from hashlib import sha256

# Verify the physical keys, multiplicities and allowances in any row order.
# Published values remain editable so discrepancies can be tested.
value_fields = set(['source'])
inventory = {
    "reference.csv": "53af286418f1e6d7e1d99e705cb0954929479401068154d5620561714a5f207e"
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

import math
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

rows = []
for p in points:
    # At zero angle a quarter turn interchanges x and y, preserving z.
    name = "A" if p["model"] in ("s13e_abc0","s13e_bac0") else p["model"]
    m = math.fsum(magnetization(name,float(p["x"])))
    g = curves[name]["gprojections"][0] / math.sqrt(2/3)
    x = m * 2.57/g
    rows.append(dict(p,actual=x,residual=x-float(p["source"]),same_g=m,second_difference=m-float(p["source"]),status="ungraded"))
with open("comparison.csv","w",newline="") as f:
    writer = csv.DictWriter(f,fieldnames=rows[0])
    writer.writeheader()
    writer.writerows(rows)
