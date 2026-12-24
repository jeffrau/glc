from fractions import Fraction
from hashlib import sha256
import csv
import json
import math

# Verify the physical keys, multiplicities and allowances in any row order.
# Published values remain editable so discrepancies can be tested.
value_fields = set(['source'])
inventory = {
    "reference.csv": "65fa3e65b3ac541b7026e8d6249d89c651fe85c3bde380a5517ca61053ec203e"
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

with open("result.json") as f:
    data = json.load(f)
values = {}

if len(data) != len({(s, d) for s, d, _, _ in data}):
    raise ValueError("Duplicate spin and anisotropy")
for spin,d,h,points in data:
    model = f"S{Fraction(spin)} D{d}"
    assert [p["q"] for p in points]==[[0],[.125],[.25],[.5]]
    bands = [p["branches"][0]["energy"] for p in points]
    if any(len(row) != 5 or not all(map(math.isfinite, row)) for row in bands):
        raise ValueError("Expected a finite series through fourth order")
    for n in (0,2,3,4):
        offset = (bands[0][n]+bands[-1][n])/2
        amplitude = (bands[0][n]-bands[-1][n])/2
        assert abs(offset if n==3 else amplitude)<2e-13
        for p,e in zip(points,bands):
            assert abs(e[1])<2e-13
            assert abs(e[n]-offset-amplitude*math.cos(2*math.pi*p["q"][0]))<2e-13
        if n==3:
            values[model,"hop",n] = amplitude
        else:
            values[model,"center",n] = offset-(3*h if n==0 else 0)

with open("reference.csv",newline="") as f:
    refs = list(csv.DictReader(f))
for row in refs:
    v = values.pop((row["model"],row["observable"],int(row["power"])))
    diff = v-float(Fraction(row["source"]))
    status = "match" if abs(diff) <= float(row["tolerance"]) else "mismatch"
    row.update(actual=v,residual=diff,status=status)
assert not values
with open("comparison.csv","w",newline="") as f:
    w = csv.DictWriter(f,fieldnames=refs[0])
    w.writeheader()
    w.writerows(refs)
