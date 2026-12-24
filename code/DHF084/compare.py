import math, csv, json
from fractions import Fraction

import csv
import json
from hashlib import sha256

# Verify the physical keys, multiplicities and allowances in any row order.
# Published values remain editable so discrepancies can be tested.
value_fields = set(['source'])
inventory = {
    "reference.csv": "a1aaaabfd2c06c966410c963fe9c8a97babb8c7133fc92b9ed3d7687bcce4570"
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
hops=glc.Result(data['tf_chain_gap']).hopping
for r in references:
    n=int(r['power'])
    c=hops[0,0,(int(r['observable'][2:-1]),0,0)]
    assert len(c)==12 and abs(c[n].imag)<1e-14
    values[r['model'],r['observable'],n]=c[n].real

comparisons=[]
for row in references:
    key = row['model'], row['observable'], int(row['power'])
    a = values.pop(key)
    delta = float(a) - float(F(row['source']))
    status = 'match' if abs(delta) <= float(row['tolerance']) else 'mismatch'
    comparisons.append(dict(row,actual=a,residual=delta,status=status))
assert not values
write_csv("comparison.csv", comparisons)
