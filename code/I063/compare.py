import math, csv, json
from fractions import Fraction

import csv
import json
from hashlib import sha256

# Verify the physical keys, multiplicities and allowances in any row order.
# Published values remain editable so discrepancies can be tested.
value_fields = set(['source'])
inventory = {
    "reference.csv": "e712da3d90dae44b370090a0b3b4e6130ee2ae7c119445a0152ec883bf4ba874"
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

import csv
import json
import math
import glc

with open("result.json") as f:
    data = json.load(f)
with open("reference.csv") as f:
    rows = list(csv.DictReader(f))

def first_pole(series,m,n):
    fit = series.dlog_pade(m,n)
    assert m+n+1 == series.order
    poles = [p for p in fit.poles if p.real>0 and abs(p.imag)<1e-10]
    if not poles:
        return None,None
    pole = min(poles,key=lambda p:p.real)
    return pole.real,glc.pade_residue(fit,pole).real

def biased(series,pole,m):
    derivative = series.derivative()/series
    shifted = glc.Series([pole,-1,0,0,0])*derivative
    fit = shifted.pade(m,4-m)
    if any(0 < p.real <= pole and abs(p.imag)<1e-10 for p in fit.poles):
        return None
    return fit.evaluate(pole)

values = {}
# At A both series are even. Remove the leading Δ² of the connected structure factor.
magnetization,structure = data["A"]
for m in (4,3):
    z,beta = first_pole(glc.Series(magnetization[::2]),m,8-m)
    z2,g = first_pole(glc.Series(structure[2::2]),m,7-m)
    values["A",m,"critical"] = math.sqrt(z)
    values["A",m,"beta"] = beta
    values["A",m,"gamma_s"] = -g
    values["A",m,"other"] = math.sqrt(z2)

for key in ("M","C"):
    s,length,*chi = map(glc.Series,data[key])
    for m in (2,1):
        pole = first_pole(s*length,m,4-m)[0]
        values[key,m,"critical moment"] = pole
        values[key,m,"critical length"] = first_pole(length,m,4-m)[0]
        if key=="M":
            for tag,series in zip(("gamma_s","gamma_s+2nu","gamma"),(s,s*length,chi[0])):
                values[key,m,tag] = biased(series,pole,m)

# Compare the independent nine-state block against the spin model at β = 0.
s,length,chi = map(glc.Series,data["M"])
for direct, physical in zip([*data["corr0"],data["chi0"]], [3*s,24*s*length,2*chi]):
    assert max(abs(a-b) for a,b in zip(direct,physical.coefficients)) < 1e-9

# At β = 1 and 50 test the singularity on the uniform chain λ = 1.
for key,b in (("R","1"),("B50","50")):
    for tag,series in zip(("gamma_s","gamma_s+2nu","gamma"),[*data["corr"+b],data["chi"+b]]):
        for m in (2,1):
            values[key,m,tag] = biased(glc.Series(series),1,m)

for row in rows:
    key,obs = row["model"],row["observable"]
    m = 4 if key=="A" else 2
    value = values[key,m,obs]
    if value is None:
        row.update(actual="", residual="", status="pole",alternate=values[key,1,obs],alternate_residual="",structure_pole="")
        continue
    other = values[key,m-1,obs]
    row.update(alternate=other,alternate_residual=other-float(row["source"]) if other is not None else "",
               structure_pole=values[key,m,"other"] if key=="A" else "")
    row.update(actual=value, residual=value-float(row["source"]), status="ungraded")

with open("comparison.csv", "w", newline="") as f:
    out = csv.DictWriter(f, fieldnames=rows[0])
    out.writeheader()
    out.writerows(rows)
