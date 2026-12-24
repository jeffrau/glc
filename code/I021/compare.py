import csv
import json
from hashlib import sha256

# Verify the physical keys, multiplicities and allowances in any row order.
# Published values remain editable so discrepancies can be tested.
value_fields = set(['source'])
inventory = {
    "reference.csv": "d1595daa960702f398a572483ccf62173a8867444eb1e7536e5b4e58f5b6e1fb"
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


import csv, json
from fractions import Fraction as F
import numpy as np
data = json.load(open("result.json"))
rows = list(csv.DictReader(open("reference.csv")))
nodes = [0,1,-1,.5,-.5,.875,-.875]
def value(m,k,n):
    return data[m+"_"+str(k)]["series"]["susceptibility_per_site"]["coefficients"][n+1]
def coefficient(m,o,n):
    j = int(o.split("^")[1])
    if n>6:
        assert j in (0,n)
        return value(m,"j2" if j else "j1",n)
    V = np.vander(nodes[:n+1],increasing=True)
    return np.linalg.solve(V,[value(m,k,n) for k in range(n+1)])[j]

with open("comparison.csv","w",newline="") as f:
    out = csv.DictWriter(f,list(rows[0])+["actual","residual","status"])
    out.writeheader()
    for row in rows:
        m, o, n = row["model"], row["observable"], int(row["power"])
        a = float(coefficient(m,o,n))
        diff = a-float(F(row["source"]))
        assert np.isfinite(a)
        out.writerow(dict(row,actual=a,residual=diff,status="match" if abs(diff)<=float(row["tolerance"]) else "mismatch"))
