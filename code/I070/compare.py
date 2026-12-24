import csv
import json
from hashlib import sha256

# Verify the physical keys, multiplicities and allowances in any row order.
# Published values remain editable so discrepancies can be tested.
value_fields = set(['source'])
inventory = {
    "reference.csv": "2f8d614a72e018ac076d843964ae61f8a3aade360e1983d8e56afc1576c6cf9e"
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
import json
import math
from fractions import Fraction
import numpy as np

with open("result.json") as f:
    data = json.load(f)
with open("reference.csv") as f:
    rows = list(csv.DictReader(f))

# Exchanging horizontal and vertical dimers changes the sign of h.
# Use the seven-point even stencil for the negative second derivative.
def chi(fields,n,h):
    e0 = fields["0"][n]
    diff = [fields[str(i*h)][n] - e0 for i in (1,2,3)]
    return -(270*diff[0] - 27*diff[1] + 2*diff[2])/(90*h*h)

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
    mixed = ""
    if o == "chi2":
        fields = data[m.split(",")[1]]
        value = chi(fields,n,.005)
        coarse = chi(fields,n,.010)
        print(m,n,"step difference",coarse-value)
        # Multiplying the field by two multiplies its response by four.
        mixed = 4*value-float(row["source"])
    elif row["x"]:
        x = row["x"]
        e = data[x]["0"] if m=="checkerboard" else data[m+","+x]
        value,poles = pade(e[:n+1],int(o[1]),int(o[2]))
        value *= 8
    else:
        variance,xi2 = data[m]
        if o == "4S":
            value = 12*variance[n]
        else:
            value = 48*math.fsum(variance[j]*xi2[n-j] for j in range(n+1))
    residual = value-float(row["source"])
    ok = abs(residual)<=float(row["tolerance"])
    row.update(actual=value,residual=residual,status="match" if ok else "mismatch",
               double_field_difference=mixed,poles=poles)
with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=rows[0])
    writer.writeheader()
    writer.writerows(rows)
