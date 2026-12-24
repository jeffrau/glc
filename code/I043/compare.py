import csv
import json
from hashlib import sha256

# Verify the physical keys, multiplicities and allowances in any row order.
# Published values remain editable so discrepancies can be tested.
value_fields = set(['source'])
inventory = {
    "reference.csv": "ee552bdb4275cb11ad98ad3a76fb99a736505b1cc52365236343b13391bd7804"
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
for key,(energy,moment) in data.items():
    name,left,right = key.split("_")
    a,b = float(left),float(right)
    for n in (2,4):
        quantity = "C_d0_as_d6" if n==4 and name!="chain" and a!=b else "C"
        values[key,quantity,n] = energy[n]/energy[0]
        if a==b:
            values[key,"d",n] = -moment[n]/a
    if a==b==.5:
        values[key,"sum",4] = fsum(energy[:5])/energy[0]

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
