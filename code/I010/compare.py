import math, csv, json
from fractions import Fraction

import csv
import json
from hashlib import sha256

# Verify the physical keys, multiplicities and allowances in any row order.
# Published values remain editable so discrepancies can be tested.
value_fields = set(['source'])
inventory = {
    "reference.csv": "ea7129db2fe2dcda1c641b7023b019c1802688373d022fb4cf902297463e3edc"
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


import statistics
import numpy as np
import csv
import json
import math
import glc

with open("result.json") as f:
    data = json.load(f)
with open("reference.csv") as f:
    rows = list(csv.DictReader(f))

models = {k: glc.Result(v) for k,v in data.items()}
for r in rows:
    if r["observable"] == "critical":
        # First positive zero of the gap raised to 1/ν. Reject poles before the root.
        point, = models[r["model"]].band_branches([[0,0]])
        a = glc.Series(point["branches"][0]["energy"])
        n = a.order
        assert n == int(r["power"])
        roots = []
        for m in [n//2-1, n//2, n//2+1]:
            fit = a.power(1/.71).pade(m,n-m)
            z = min(q.real for q in np.roots(fit.numerator[::-1])
                    if abs(q.imag)<1e-8 and q.real>0)
            if not any(abs(q.imag)<1e-8 and 0<q.real<=z for q in fit.poles):
                roots.append(z)
        value = statistics.median(roots)
        r.update(actual=value, residual=value-float(r["source"]), status="ungraded", bare="")
        continue
    rung, branch = map(int, r["model"].split("_"))
    spin, j = ("0.5" if rung < 5 else "1.5"), float(r["x"])
    # Five intervals per leg. At the second corner both branches coincide.
    if j <= 5:
        q = [j/10, 0]
    elif j <= 10:
        q = [.5+(j-5)/30, (j-5)/15]
    else:
        q = [2*(15-j)/15, (15-j)/15]
    point, = models[spin].band_branches([q])
    bands = point["branches"]
    assert len(bands) == (1 if j == 10 else 2)
    a = glc.Series(bands[-1 if branch else 0]["energy"])
    x = 1/rung
    n = a.order
    assert n == int(r["power"])
    fits = []
    for m in [n//2-1, n//2, n//2+1]:
        fit = a.pade(m,n-m)
        if not any(abs(p.imag) < 1e-8 and 0 < p.real <= x for p in fit.poles):
            fits.append(fit.evaluate(x))
    bare = a.evaluate(x)
    value = statistics.median(fits) if fits else bare
    r.update(actual=value, residual=value-float(r["source"]), status="ungraded", bare=bare)

with open("comparison.csv", "w", newline="") as f:
    out = csv.DictWriter(f, fieldnames=rows[0])
    out.writeheader()
    out.writerows(rows)
