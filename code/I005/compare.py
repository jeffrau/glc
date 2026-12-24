import math, csv, json
from fractions import Fraction

import csv
import json
from hashlib import sha256

# Verify the physical keys, multiplicities and allowances in any row order.
# Published values remain editable so discrepancies can be tested.
value_fields = set(['source'])
inventory = {
    "reference.csv": "4d2291ff8d4df491b80280aad0ecc833148068ff926ffb8e76e6c8ce5aa97465"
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


import json, csv
import numpy as np

values = {}
for name, hops in json.load(open("result.json")).items():
    d = {r:np.array(a) for i,j,r,a in hops if i==j==0}
    for i,j,r,a in hops:
        assert np.allclose(a, d[r] if i==j else 0, atol=2e-11, rtol=0)
    if name=="spinon":
        for m in range(13):
            c = sum((np.convolve(a,d[m-r])[:13] for r,a in d.items() if m-r in d),np.zeros(13))
            values[name,"sq"+str(2*m)] = 16*(2 if m else 1)*c
            if m>1:
                assert np.max(abs(32*c)) < 2e-11
    else:
        for m in d:
            if m>=0:
                values[name,f"t({2*m})"] = d[m]+d[-m] if m else d[0]
rows = list(csv.DictReader(open("reference.csv")))
with open("comparison.csv","w") as f:
    w = csv.DictWriter(f,list(rows[0])+["actual","residual","status"])
    w.writeheader()
    for row in rows:
        a = values[row["model"],row["observable"]][int(row["power"])]
        diff = a-float(row["source"])
        w.writerow(dict(row, actual=a, residual=diff, status="match" if abs(diff)<=float(row["tolerance"]) else "mismatch"))
