import csv
import json
from hashlib import sha256

# Verify the physical keys, multiplicities and allowances in any row order.
# Published values remain editable so discrepancies can be tested.
value_fields = set(['source'])
inventory = {
    "reference.csv": "c6e21d7fec95743ddcfa8aa9e61766fa336166f40ddbd5362a878c100980c693"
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

import math
import json, csv, math

with open("result.json") as f:
    data = json.load(f)
with open("reference.csv") as f:
    targets = list(csv.DictReader(f))

magnetic, trimers = data
with open("weights.json") as f:
    weights = json.load(f)
# Three equivalent pairs per trimer, three spins per trimer, isolated energy −3−6K.
pairs = {(j,k):(e+5+10*k, scaled+5+60*k) for j,k,e,scaled in trimers}
results = []
for row in targets:
    o, x = row["observable"], row["x"]
    if o in ("f13","f14"):
        key = (.82,float(x)) if o=="f13" else (float(x),.05)
        actual, diagnostic = pairs[key]
        row["six_times_field_minus_source"] = diagnostic - float(row["source"])
    else:
        component = int(o.startswith(("f4","f8b","f10","f12b")))
        stencil = weights[o+"_"+row["power"]+"_"+x]
        actual = math.fsum(magnetic[i][component]*w for i,w in stencil)
        row["six_times_field_minus_source"] = ""
    delta = actual - float(row["source"])
    status = "match" if abs(delta) <= float(row["tolerance"]) else "mismatch"
    results.append(dict(row, actual=actual, residual=delta, status=status))
with open("comparison.csv","w",newline="") as f:
    writer = csv.DictWriter(f,fieldnames=results[0])
    writer.writeheader()
    writer.writerows(results)
