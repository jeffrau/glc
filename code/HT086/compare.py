import math, csv, json
from fractions import Fraction

import csv
import json
from hashlib import sha256

# Verify the physical keys, multiplicities and allowances in any row order.
# Published values remain editable so discrepancies can be tested.
value_fields = set(['source'])
inventory = {
    "reference.csv": "6c6c4c1fe5d41d399ce8bcdf33489dcbd31f56d67497aaec75d785a7252e32e5"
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


"""Convert Var(2Sˣ) per site to Jou and Chen's polynomials in ζ = Jz/Jx."""
import csv
import json
from fractions import Fraction as F
from math import factorial

with open("result.json") as f:
    data = json.load(f)
with open("reference.csv") as f:
    rows = list(csv.DictReader(f))

def fit(x, y):
    p = list(map(F,y))
    for k in range(1,len(p)):
        for j in range(len(p)-1,k-1,-1):
            p[j] = (p[j]-p[j-1])/(x[j]-x[j-k])
    q = [p[-1]]
    for j in reversed(range(len(p)-1)):
        q = [a-x[j]*b for a,b in zip([p[j]]+q,q+[0])]
    return q

values = {}
for lattice, samples in data.items():
    for n in range(1,8):
        # At integer ζ, Pauli traces times 2ⁿ n! are integers, including
        # the partition-function subtraction. Reject ambiguous rounding.
        points = [(F(z), col[n]*2**n*factorial(n)) for z,col in samples]
        assert all(abs(v-round(v)) < 1/64 for z,v in points[:7])
        poly = fit(*zip(*[(z,round(v)) for z,v in points[:7]]))
        assert all(v.denominator==1 for v in poly) and not any(poly[n:])
        for z,v in points[7:]:
            assert abs(sum(c*z**k for k,c in enumerate(poly))-v) < 1/64
        for k,a in enumerate(poly[:n]):
            values[lattice,n,k] = int(a)

for row in rows:
    actual = values[row["model"],int(row["power"]),int(row["observable"].split("_")[1])]
    residual = actual-int(row["source"])
    row.update(actual=actual,residual=residual,
               status="match" if abs(residual)<=F(row["tolerance"]) else "outside")
with open("comparison.csv","w",newline="") as f:
    writer = csv.DictWriter(f,fieldnames=rows[0])
    writer.writeheader()
    writer.writerows(rows)
