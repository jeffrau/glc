import math, csv, json
from fractions import Fraction

import csv
import json
from hashlib import sha256

# Verify the physical keys, multiplicities and allowances in any row order.
# Published values remain editable so discrepancies can be tested.
value_fields = set(['source'])
inventory = {
    "reference.csv": "e2cfde2e7221759a4539280849bd8c7b3fd16032871aae0938f8a843fa020ef3"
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
    a = models[r["model"]+"_"+r["x"]].series("energy_per_site")
    assert abs(a.coefficients[0]+.375) < 1e-12
    x = 1
    n = a.order
    assert n == int(r["power"])
    fits = []
    diagnostics = {}
    for m in [n//2-1, n//2, n//2+1]:
        fit = a.pade(m,n-m)
        diagnostics[f"fit_{m}_{n-m}"] = fit.evaluate(x)
        diagnostics[f"first_pole_{m}_{n-m}"] = min((p.real for p in fit.poles if abs(p.imag)<1e-8 and p.real>0),default="")
        if not any(abs(p.imag) < 1e-8 and 0 < p.real <= x for p in fit.poles):
            fits.append(fit.evaluate(x))
    bare = a.evaluate(x)
    value = statistics.median(fits) if fits else bare
    r.update(actual=value, residual=value-float(r["source"]), status="ungraded", bare=bare, **diagnostics)

with open("comparison.csv", "w", newline="") as f:
    out = csv.DictWriter(f, fieldnames=rows[0])
    out.writeheader()
    out.writerows(rows)
