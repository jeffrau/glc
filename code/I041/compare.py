import math, csv, json
from fractions import Fraction

import csv
import json
from hashlib import sha256

# Verify the physical keys, multiplicities and allowances in any row order.
# Published values remain editable so discrepancies can be tested.
value_fields = set(['source'])
inventory = {
    "reference.csv": "72850e5875256a36fcc9bb9a875a379e1539a806d5d21b6115f14b380f8226c3"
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

"""Use the same seventh-order auxiliary cutoff and repeated pair insertions as Davis."""
import csv, json
import numpy as np

with open("result.json") as f:
    data = json.load(f)

series = {}
powers = np.array([2,4,6])
X = np.arange(1.,5.)[:,None] ** powers
for key,samples in data.items():
    name,s = key.split("_")
    z = dict(chain=2,square=4,sc=6,bcc=8)[name]
    r = 1/(2*z*float(s))  # Successive longitudinal insertion on one spin pair.
    raw = np.array(samples)[:,2:] / (-z*float(s)**2/2)
    A = np.linalg.solve(X[:3],raw[:3])
    assert np.allclose(X[3] @ A,raw[3],rtol=1e-10,atol=1e-12)

    # Remove insertions already counted at each lower order, then sum the geometric tail.
    E = (A-r*np.column_stack((np.zeros(3),A[:,:-1])))/(1-r)
    # Differentiate each energy denominator with respect to the ordering field.
    D = E * (np.arange(6)+1/(1-r))/2
    series[key] = dict(C=E.sum(axis=1),D=D.sum(axis=1),
                       E7=E[:,-1],D7=D[:,-1],H7=(1-powers)*E[:,-1])

with open("reference.csv") as f:
    rows = list(csv.DictReader(f))
with open("comparison.csv","w",newline="") as f:
    w = csv.DictWriter(f,list(rows[0])+["actual","residual","status"])
    w.writeheader()
    for row in rows:
        key,obs = row["model"],row["observable"]
        if obs in ("C","D"):
            a = series[key][obs][int(row["power"])//2-1]
        else:
            name,s,anisotropy = key.split("_")
            v = series[f"{name}_{s}"]
            x = 1-float(anisotropy)
            a = 1+v["C"] @ x**powers if obs in ("III","IV") else v[obs] @ x**powers
        diff = float(a)-float(row["source"])
        w.writerow(dict(row,actual=float(a),residual=diff,
                        status="match" if abs(diff)<=float(row["tolerance"]) else "mismatch"))
