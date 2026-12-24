import csv
import json
from hashlib import sha256

# Verify the physical keys, multiplicities and allowances in any row order.
# Published values remain editable so discrepancies can be tested.
value_fields = set(['source'])
inventory = {
    "reference.csv": "4b654d73fd6bf197c87fec7a00ecdedac9f99c82eb987898b949abf19b0e3466"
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
# Eqs. (6.4) and (6.7) repeat the self-energy insertions through order n.
def correction(a,b,c,n):
    r = b/a
    return a/(1-r-(c/a-r*r if n == 6 else 0))

for key,row in data.items():
    s = float(key.split("_")[1])
    e,m,t = row["energy"],row["moment"],row["bond"]
    for j,v in enumerate(t):
        assert abs(v-(1-j)*e[j]) < 1e-11
    c = [e[j]/e[0] for j in (2,4,6)]
    dm = [m[j]/s for j in (2,4,6)]
    bond = [t[j]/e[0] for j in (2,4,6)]
    for n in (4,6):
        total = values[key,"E",n] = fsum(e[:n+1])/e[0]
        values[key,"1000_delta",n] = 1000*e[n]/e[0]
        values[key,"xi",n] = fsum(m[:n+1])/s
        values[key,"eta",n] = fsum(t[:n+1])/e[0]
        full = values[key,"sum_E",n] = 1+correction(*c,n)
        values[key,"sum_delta",n] = 1000*(full-total)
        # Differentiate the rational function along each measured field derivative.
        for label,derivative in [("sum_xi",dm),("sum_eta",bond)]:
            step = [x+1e-20j*y for x,y in zip(c,derivative)]
            values[key,label,n] = 1+correction(*step,n).imag/1e-20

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
