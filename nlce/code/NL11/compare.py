import math, csv, json
import csv
import json
from hashlib import sha256

# Verify the physical keys, multiplicities and allowances in any row order.
# Published values remain editable so discrepancies can be tested.
value_fields = set(['source'])
inventory = {
    "reference.csv": "739f313295bf7ab254ca439c62606bd784c9a76afdb2221cb112355188c3f91f"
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

import json, csv
with open("result.json") as f:
    data = json.load(f)
with open("reference.csv") as f:
    targets = list(csv.DictReader(f))

import numpy as np
from fractions import Fraction
with open("graphs.json") as f:
    runs = json.load(f)["runs"]
with open("weights.json") as f:
    weights = json.load(f)

def cumulative(name,p):
    # A whole component requires all its sites present and all exterior neighbours absent.
    graphs = data[name]
    shapes = {}
    for part in weights["parts"]:
        key = part["job"]
        if key in graphs:
            a,b = int(part["occupied"]),int(part["boundary"])
            mult = int(part["occurrences"])*p**a*(1-p)**b
            s = part["shape"]
            shapes[s] = shapes.get(s,0)+float(mult)*np.asarray(graphs[key])
    layers = [0]*5
    for row in weights["factors"]:
        n = int(row["order"])
        layers[n] += float(Fraction(row["coefficient"]))*shapes.get(row["shape"],0)
    return layers  # Factors include subtractions through the indicated order.

curves = {}
for name in ("A","B","Ap","Bp"):
    _,_,c2,c3,c4 = cumulative(name,Fraction(19,20) if name.endswith("p") else 1)
    curves[name,3] = 8.31446261815324*(c2+c3)/2
    curves[name,4] = 8.31446261815324*(c2+2*c3+c4)/4
Kx,Ky,Kz = cumulative("chi",Fraction(43,50))[2]
scale = 2.57**2*.1*6.02214076e23*(9.2740100783e-24)**2/(3*1.602176634e-22)
for permutation,component in [("abc",Kx),("bac",Ky)]:
    for denom in [0,8,4]:
        theta = np.pi/denom if denom else 0
        label = permutation+str(denom)
        curves[label,2] = scale*(np.cos(theta)**2*Kz+np.sin(theta)**2*component)

with open("coordinates.json") as f:
    indices = json.load(f)
def evaluate(name,quantity,n,t):
    idx = indices[name][str(t)]
    y = curves[name,n][idx]
    if quantity=="chi":
        # Remove the unknown constant crystal field term at the highest displayed T.
        y -= curves[name,n][max(indices[name].values())]
    return y

results = []
for row in targets:
    actual = evaluate(row["model"],row["observable"],int(row["power"]),float(row["x"]))
    delta = actual-float(row["source"])
    results.append(dict(row,actual=actual,residual=delta,
                        status="match" if abs(delta)<=float(row["tolerance"]) else "mismatch"))
with open("comparison.csv","w",newline="") as f:
    writer = csv.DictWriter(f,fieldnames=results[0])
    writer.writeheader()
    writer.writerows(results)
