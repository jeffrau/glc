import csv
import json
from hashlib import sha256

# Verify the physical keys, multiplicities and allowances in any row order.
# Published values remain editable so discrepancies can be tested.
value_fields = set(['source'])
inventory = {
    "reference.csv": "4453b1c76198cb7871cbcefdcdde6fccd51ba2fc2c0f2021eaf861b22e1ad192"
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


def key(row):
    return (row['model'], row['observable'], int(row['power']))

import csv, json
from fractions import Fraction
from math import fsum

with open("result.json") as f:
    data = json.load(f)
values = {}
for key,row in data.items():
    s = float(key.split("_")[1])
    e,m,t = row["energy"],row["moment"],row["zz"]
    # Check Eq. (21) against an independent measurement of longitudinal bonds.
    assert all(abs(v-(1-j)*e[j]) < 1e-12 for j,v in enumerate(t))
    for j in (2,4):
        values[key,"C"+str(j),j] = e[j]/e[0]
        values[key,"D"+str(j),j] = -m[j]/s
    values[key,"energy",4] = fsum(e)/e[0]
    values[key,"minus_eta",4] = fsum(t)/e[0]
    values[key,"xi",4] = fsum(m)/s

with open("reference.csv") as f:
    rows = list(csv.DictReader(f))
with open("comparison.csv","w",newline="") as f:
    w = csv.DictWriter(f,list(rows[0])+["actual","residual","status"])
    w.writeheader()
    for row in rows:
        a = float(values[row["model"],row["observable"],int(row["power"])])
        diff = a - float(Fraction(row["source"]))
        w.writerow(dict(row,actual=a,residual=diff,
                        status="match" if abs(diff)<=float(row["tolerance"]) else "mismatch"))
