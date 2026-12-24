import math, csv, json
from fractions import Fraction

import csv
import json
from hashlib import sha256

# Verify the physical keys, multiplicities and allowances in any row order.
# Published values remain editable so discrepancies can be tested.
value_fields = set(['source'])
inventory = {
    "reference.csv": "6e2614a8a7d1bb05fe2683daf157b4fbca458cfbab68342f3e780a8933599a4c"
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

def read_csv(filename):
    with open(filename, encoding='utf-8', newline='') as stream:
        return list(csv.DictReader(stream))

def write_csv(filename, rows):
    with open(filename, 'w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)

import csv, json, glc, math
from fractions import Fraction as F
with open("result.json") as f:
    data = json.load(f)
references = read_csv("reference.csv")
values = {}
for r in references:
    kind,m,n=r['observable'].split('_')
    m,n=int(m),int(n)
    order=int(r['power'])
    assert order==m+n+1
    a=glc.Series(data[r['model']][:order+1])
    fit=a.dlog_pade(m,n)
    z=min(fit.poles,key=lambda p:abs(p-1))
    assert abs(z.imag)<1e-8
    v=z if kind=='pole' else glc.pade_residue(fit,z)
    values[r['model'],r['observable'],order]=v.real

comparisons=[]
for row in references:
    key = row['model'], row['observable'], int(row['power'])
    a = values.pop(key)
    delta = float(a) - float(F(row['source']))
    status = 'match' if abs(delta) <= float(row['tolerance']) else 'mismatch'
    comparisons.append(dict(row,actual=a,residual=delta,status=status))
assert not values
write_csv("comparison.csv", comparisons)
