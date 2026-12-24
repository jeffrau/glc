import csv
import json
from hashlib import sha256

# Verify the physical keys, multiplicities and allowances in any row order.
# Published values remain editable so discrepancies can be tested.
value_fields = set(['source'])
inventory = {
    "reference.csv": "a1df2cb7277e3938f389ca1eb2f599a287640b0c1becce1921211e200979bc2d"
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

import math, csv, json
from fractions import Fraction

import csv, json, math
from fractions import Fraction

with open("result.json") as f:
    data = json.load(f)
with open("reference.csv") as f:
    refs = list(csv.DictReader(f))
values = {}

import glc
band, = glc.Result(data).band_branches([[0,0,0]])
gap, = [b for b in band["branches"] if b["multiplicity"]==3]
for name, terms in (("energy",data["series"]["energy_per_site"]["coefficients"]), ("gap",gap["energy"])):
    assert len(terms) == data["computed_order"]+1 == band["known_order"]+1
    for k,v in enumerate(terms):
        values["tfim_pyro",name,k] = v

assert len(values) == len(refs)
with open("comparison.csv", "w") as f:
    output = csv.DictWriter(f, fieldnames=list(refs[0])+["actual","residual","status"])
    output.writeheader()
    for r in refs:
        v = values[r["model"], r["observable"], int(r["power"])]
        delta = v - float(Fraction(r["source"]))
        assert math.isfinite(delta)
        status = "match" if abs(delta) <= float(r["tolerance"]) else "disputed"
        output.writerow(dict(r,actual=v,residual=delta,status=status))
