import csv
import json
from hashlib import sha256

# Verify the physical keys, multiplicities and allowances in any row order.
# Published values remain editable so discrepancies can be tested.
value_fields = set(['source'])
inventory = {
    "reference.csv": "682ac0237cbc351687a0f386bc9588af5a1e708edc265db96ab1e322d7278f26"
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

import glc
def evaluate(r):
    label = r["observable"]
    calc = glc.Result(data[str(float(r["x"]))])
    c = calc.series("energy_per_site") if label[0]=="E" else calc.expectation("staggered")
    assert c.order==10 and max(map(abs,c.coefficients[1::2]))<1e-12
    s = glc.Series(c.coefficients[::2])
    if label[0]=="M":
        s = s.compose(glc.Series([0,2,-1,0,0,0]))
    fit = s.pade(int(label[1]),int(label[2]))
    poles = [z.real for z in fit.poles if abs(z.imag)<1e-8 and 0<z.real<=1]
    return fit.evaluate(1), min(poles,default="")

with open("comparison.csv","w",newline="") as f:
    out = csv.DictWriter(f,list(rows[0])+["actual","residual","status","consumed_order","first_pole"])
    out.writeheader()
    for row in rows:
        m, o, n = row["model"], row["observable"], int(row["power"])
        a, pole = evaluate(row)
        diff = a-float(F(row["source"]))
        assert np.isfinite(a)
        out.writerow(dict(row,actual=a,residual=diff,status="ungraded",consumed_order=2*sum(map(int,o[1:])),first_pole=pole))
