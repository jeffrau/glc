import csv
import json
from hashlib import sha256

# Verify the physical keys, multiplicities and allowances in any row order.
# Published values remain editable so discrepancies can be tested.
value_fields = set(['source'])
inventory = {
    "reference.csv": "576b014c5307844749a695771ed2f44d9419d912f8771abb667c6aa3c4410ded"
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


import csv
from fractions import Fraction
import json
import numpy as np

with open("result.json") as f:
    data = json.load(f)
with open("reference.csv") as f:
    rows = list(csv.DictReader(f))

def pade(a, l, m):
    matrix = [[a[n-j] if n>=j else 0 for j in range(1,m+1)] for n in range(l+1,l+m+1)]
    q = np.r_[1, np.linalg.solve(matrix, -np.array(a[l+1:l+m+1]))]
    p = np.convolve(q, a)[:l+1]
    assert max(abs(np.convolve(q, a)[l+1:l+m+1])) < 1e-11
    poles = [v.real for v in np.roots(q[::-1]) if abs(v.imag)<1e-9 and 0<v.real<=1]
    return sum(p)/sum(q), poles

for row in rows:
    m,o,n = row["model"],row["observable"],int(row["power"])
    poles = []
    if not row["x"]:
        energy, strong, weak = data[m]
        value = 8*energy[n] if o=="8E" else 12*(weak[n]-strong[n])
    elif o.startswith("D"):
        value,poles = pade(data["D,"+row["x"]], int(o[1]), int(o[2]))
    else:
        e = data[m+","+row["x"]][:n+1]
        if o.endswith("22"):
            value,poles = pade(e,2,2)
        else:
            value = sum(e)
        value *= 8
    residual = value - float(row["source"])
    status = "match" if abs(residual)<=float(row["tolerance"]) else "mismatch"
    row.update(actual=value, residual=residual, status=status, poles=poles)
with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=rows[0])
    writer.writeheader()
    writer.writerows(rows)
