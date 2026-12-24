import math, csv, json
import csv
import json
from hashlib import sha256

# Verify the physical keys, multiplicities and allowances in any row order.
# Published values remain editable so discrepancies can be tested.
value_fields = set(['source'])
inventory = {
    "reference.csv": "901c77519ca111300cafaa3cac7d0968be208e51dfe14604bf4cd99a49b488f5"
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


from fractions import Fraction
import csv, json

with open("result.json") as f:
    data = json.load(f)
with open("reference.csv") as f:
    targets = list(csv.DictReader(f))

values = {}
def series(m,o,seq):
    values.update({(m,o,n):v for n,v in enumerate(seq)})

# Two honeycomb spins per hexagon. For the single-flavour mapping
# add back the frozen stabilizer before converting to a per-spin value.
for model,name in [("axis","z"), ("yy","y")]:
    series(model,"energy",[(Fraction(v)-(Fraction(1,2) if n==0 and name=="z" else 0))/2
                           for n,v in enumerate(data[name]["energy"])])
series("axis","gap",map(Fraction,data["z"]["gap"]))
series("polarized","gap",data["polarized"])
for name in ("x","y"):
    for w in (6,7):
        vacuum = [(v-(w/2 if name=="x" and n==0 else 0))/(2*w)
                  for n,v in enumerate(data[f"{name}_{w}"][0])]
        if w==6:
            prefix = vacuum
        else:
            assert max(abs(a-b) for a,b in zip(prefix,vacuum)) < 1e-12
            series(name,"energy",vacuum)
    # Circumference six includes the ordering wavevector of both
    # signs of the triangular hopping on each colour sublattice.
    series(name,"gap",min(b["energy"] for b in data[name+"_6"][1]))

results = []
for row in targets:
    m, o, n = row["model"], row["observable"], int(row["power"])
    value = values[m,o,n]
    source = Fraction(row["source"])
    if isinstance(value, Fraction):
        delta = value - source
    else:
        delta = value - float(source)
    status = "match" if abs(delta) <= float(row["tolerance"]) else "mismatch"
    results.append(dict(row, actual=value, residual=delta, status=status))

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=results[0])
    writer.writeheader()
    writer.writerows(results)
