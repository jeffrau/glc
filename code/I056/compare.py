import csv
import json
from hashlib import sha256

# Verify the physical keys, multiplicities and allowances in any row order.
# Published values remain editable so discrepancies can be tested.
value_fields = set(['source'])
inventory = {
    "reference.csv": "d9f35e765fb708f29b7631487b7bf9db14211da3291245eb36653bd2144d82fa"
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


import numpy as np
import csv
import json
import math
from fractions import Fraction
import glc

with open("result.json") as f:
    data = json.load(f)
with open("reference.csv") as f:
    rows = list(csv.DictReader(f))

for r in rows:
    kind = r["model"]
    if kind == "longitudinal":
        s = glc.Result(data[r["x"]]).series("susceptibility_per_site")
        v = s.coefficients
    else:
        # Translation reverses the probe sign. Energy at order n is even in t
        # with degree at most n, so five squared-field nodes suffice through nine.
        t = np.array(list(data[kind]),float)
        e = np.array(list(data[kind].values()))
        u = (t/max(t))**2
        p = np.polynomial.polynomial.polyfit(u,e,4)
        assert max(abs(np.polynomial.polynomial.polyval(u,p).T-e).flat)<1e-10
        v = -2*p[1,2:]/max(t)**2
    assert len(v)==8
    start = {"transverse":0, "longitudinal":2, "plaquette":4}[kind]
    assert all(abs(x)<1e-10 for x in v[:start])
    a = glc.Series(v[start:])
    m = {0:4, 2:2, 4:1}[start]
    value = 1/a.pade(m,a.order-m).evaluate(1)
    other = 1/a.pade(a.order-m,m).evaluate(1)
    r.update(actual=value,residual=value-float(r["source"]),status="ungraded",alternate=other)

with open("comparison.csv", "w", newline="") as f:
    out = csv.DictWriter(f, fieldnames=rows[0])
    out.writeheader()
    out.writerows(rows)
