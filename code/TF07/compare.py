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
    "reference.csv": "aefe275a899fb5ac3486c56131f255b3b42011a414b87f8d44587223c6624914"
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

with open("result.json") as f:
    data = json.load(f)
with open("reference.csv") as f:
    targets = list(csv.DictReader(f))
import glc

def pole(a,m,n):
    assert len(a)==m+n+2
    fit=glc.Series(a).dlog_pade(m,n)
    roots=[z for z in fit.poles if z.real>0 and abs(z.imag)<1.e-9]
    if not roots:
        return None,None
    p=min(roots,key=lambda z:z.real)
    return 1/p.real, glc.pade_residue(fit,p).real

results=[]
for r in targets:
    moment, structure, gap = data[r["model"]]
    o = r["observable"]
    if o=="beta":
        a=b=pole(moment[::2],1,1)[1]
    else:
        def estimate(m,n):
            field,f = pole(gap,m,n)
            _,minus_t = pole(structure,m,n)
            return {"t":-minus_t,"f":f,"critical_field":field,
                    "t_plus_f": None if f is None else f-minus_t}[o]
        a,b=estimate(1,2),estimate(2,1)
    results.append(dict(r,fit_A=a,fit_B=b,actual=a,residual=a-float(r["source"]),status="ungraded"))

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=results[0])
    writer.writeheader()
    writer.writerows(results)
