import math, csv, json
import csv
import json
from hashlib import sha256

# Verify the physical keys, multiplicities and allowances in any row order.
# Published values remain editable so discrepancies can be tested.
value_fields = set(['source'])
inventory = {
    "reference.csv": "1e83c290dbad9e04a60028ad6dbc13718aefb2ecaa253b61080f29913afbf92b"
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

for k in (3,4):
    lo, hi = f"K{k} low", f"K{k} high"
    exact = list(map(Fraction, data[lo]["rational"]))
    series(lo,"energy",exact + data[lo]["energy"][len(exact):])
    planes = [list(map(Fraction, a)) for a in data[lo]["planes"]]
    assert planes[0] == planes[-1]
    series(lo,"gap",min(planes))
    series(hi,"energy",data[hi]["energy"])
    series(hi,"gap",min(b["energy"] for b in data[hi]["gamma"]))
series("K3 low","double",next(b["energy"] for b in data["double"] if b["energy"][1]==0))
# For Eq. (18) the reference projects the second-order matrix on the
# normalized open-chain sine vectors in increasing first-order energy.
for k in (5,6):
    lo, hi = f"K{k} low", f"K{k} high"
    for name in [lo,hi]:
        series(name,"energy",data[name]["energy"])
        series(name,"gap",min(b["energy"] for b in data[name]["gamma"]))
    series(lo,"off",min(b["energy"] for b in data[lo]["off"]))
    for point in ("gamma","off"):
        for j, v in enumerate(sorted(b["energy"] for b in data[hi][point]),1):
            series(hi,point+str(j),v)
series("periodic","gap",min(b["energy"] for b in data["K9 high"]["gamma"]))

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
