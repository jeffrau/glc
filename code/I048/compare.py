import csv
import json
from hashlib import sha256

# Verify the physical keys, multiplicities and allowances in any row order.
# Published values remain editable so discrepancies can be tested.
value_fields = set(['source'])
inventory = {
    "reference.csv": "920616d6a8c64c537ce810e4b0815829ca1d7c3e6b756d86e0f643605b7c9cf7"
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
from fractions import Fraction as F
import numpy as np
data = json.load(open("result.json"))
rows = list(csv.DictReader(open("reference.csv")))

def value(m,o,n):
    x,y = map(float,m.split(",")) if "," in m else (0,0)
    r = data[m] if m in data else data["uud_layer"]
    def h(i,j,p):
        return sum(complex(*t["coefficients"][p])*np.exp(2j*np.pi*(
            (x-y)*t["delta"][0]+(x+2*y)*t["delta"][1]+(j-i)*x))
            for t in r["hopping"] if (t["a"],t["b"])==(i,j))
    if o=="gap_Gamma": return h(0,0,n).real
    bias = 1.5 if n==0 else 0
    if o=="energy": return r["series"]["energy_per_cell"]["coefficients"][n]/3+bias/6
    if o in ("particle","gap_plus"): return h(2,2,n).real+bias
    # Degenerate up sites. Follow the lower eigenvector of the first hopping matrix.
    def matrix(p):
        return np.array([[h(i,j,p) for j in range(2)] for i in range(2)])
    vals,U = np.linalg.eigh(matrix(1))
    v = U[:,0]
    return (v.conj()@matrix(n)@v).real-bias

with open("comparison.csv","w",newline="") as f:
    out = csv.DictWriter(f,list(rows[0])+["actual","residual","status"])
    out.writeheader()
    for row in rows:
        m, o, n = row["model"], row["observable"], int(row["power"])
        a = float(value(m,o,n))
        diff = a-float(F(row["source"]))
        assert np.isfinite(a)
        out.writerow(dict(row,actual=a,residual=diff,status="match" if abs(diff)<=float(row["tolerance"]) else "mismatch"))
