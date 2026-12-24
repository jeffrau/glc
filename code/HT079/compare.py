import math, csv, json
from fractions import Fraction

import csv
import json
from hashlib import sha256

# Verify the physical keys, multiplicities and allowances in any row order.
# Published values remain editable so discrepancies can be tested.
value_fields = set(['source'])
inventory = {
    "reference.csv": "b4b698e18ad296ebcc0d4a7d9af762a1a4ac60c448f7fd32f8721ed7c5068821"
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


"""Extract the Table 1 numerators from the free energy per spin, Eqs. (2)–(4)."""
import csv
import json
from fractions import Fraction as F
from math import factorial

with open("result.json") as f:
    data = json.load(f)
with open("reference.csv") as f:
    rows = list(csv.DictReader(f))

def fit(samples):
    # Divided differences on h² followed by nested multiplication.
    p = list(map(F, samples))
    for k in range(1,len(p)):
        for j in range(len(p)-1,k-1,-1):
            p[j] = (p[j]-p[j-1])/(j*j-(j-k)**2)
    q = [p[-1]]
    for j in reversed(range(len(p)-1)):
        q = [a-j*j*b for a,b in zip([p[j]]+q,q+[0])]
    return q

values = {}
for lattice in ("sc","bcc","fcc","diamond"):
    grid = data[lattice]
    for m in range(2,len(grid[0])):
        poly = fit([z[m] for z in grid])
        assert not any(poly[m//2+1:])
        # M = (1/β) ∂ₕ log Z per spin. Its cubic term is −χ₃ h³.
        # Here x=2β, so 2^n cancels the printed denominator.
        for obs,k,scale in [("a",1,8), ("b",2,-192)]:
            n = m-2*k
            if n >= 0:
                values[lattice,obs,n] = poly[k]*scale*factorial(n)
    assert values[lattice,"a",0] == values[lattice,"b",0] == 1

for n,chi in enumerate(data["linear"][1:]):
    a = 4*factorial(n)*F(chi)
    assert values.get(("diamond","a",n),a) == a
    values["diamond","a",n] = a

for row in rows:
    actual = values[row["model"],row["observable"],int(row["power"])]
    residual = actual-F(row["source"])
    row.update(actual=actual, residual=residual,
               status="match" if abs(residual)<=F(row["tolerance"]) else "outside")
with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=rows[0])
    writer.writeheader()
    writer.writerows(rows)
