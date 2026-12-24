import csv
import json
from hashlib import sha256

# Verify the physical keys, multiplicities and allowances in any row order.
# Published values remain editable so discrepancies can be tested.
value_fields = set(['source'])
inventory = {
    "reference.csv": "2f7679003a6130dafe72f938fcf8a07ec25af13386cfb4787b7669da8e90e305"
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
from fractions import Fraction as F
import numpy as np
data = json.load(open("result.json"))
rows = list(csv.DictReader(open("reference.csv")))
from itertools import combinations, permutations
from math import factorial
def divide(a,b):
    q = []
    for j in range(6):
        q.append((a[j]-sum(q[k]*b[j-k] for k in range(j)))/b[0])
    return np.array(q)

weights, sums = {}, {}
for size, edges, count, x, e, amps in data:
    a = amps["0"]
    energy = e[:6] - divide(np.arange(1,7)*a[1:7],a)
    norm, moment = np.zeros(6), np.zeros(6)
    for i,w in amps.items():
        if i=="U": continue
        v = np.array(w[:6])/2**np.arange(6)
        square = np.convolve(v,v)[:6]
        norm += square
        moment += (size/2-int(i).bit_count())*square
    weight = np.array([energy,divide(moment,norm),divide(amps["U"],a)])
    for k in range(1,size):
        for sub in combinations(range(size),k):
            restrictions = [(i,j) for i,j in edges if i in sub and j in sub]
            if len(restrictions)<k-1: continue
            key = min(tuple(sorted(tuple(sorted((p.index(i),p.index(j)))) for i,j in restrictions))
                      for p in permutations(sub))
            weight -= weights.get((x,k,key),0)
    weights[x,size,tuple(map(tuple,edges))] = weight
    sums[x] = sums.get(x,0)+count*weight

with open("comparison.csv","w",newline="") as f:
    out = csv.DictWriter(f,list(rows[0])+["actual","residual","status"])
    out.writeheader()
    for row in rows:
        m, o, n = row["model"], row["observable"], int(row["power"])
        a = float(sums[float(m)]["IMR".index(o),n-1]*(-1)**(n-1)*factorial(n-1))
        diff = a-float(F(row["source"]))
        assert np.isfinite(a)
        out.writerow(dict(row,actual=a,residual=diff,status="match" if abs(diff)<=float(row["tolerance"]) else "mismatch"))
