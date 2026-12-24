from fractions import Fraction
from hashlib import sha256
import csv
import json

# Verify the physical keys, multiplicities and allowances in any row order.
# Published values remain editable so discrepancies can be tested.
value_fields = set(['source'])
inventory = {
    "reference.csv": "4a2db269f7cc0f4b9dca7f2f155d7478ee34724be421d70a359f76a39dc7bb88"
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

with open("result.json") as f:
    data = json.load(f)
values = {}

# Resolve the physical dispersions on either side of each crossing.
for x,y,h,vacuum,points in data:
    assert [p["q"] for p in points]==[[0],[.25],[.5]]
    crossing = round(h)
    side = "hole" if h>crossing else "particle"
    model = f"h{crossing} {side}"
    bands = [p["branches"][0]["energy"] for p in points]
    assert all(abs(b[0]-.25)<2e-13 for b in bands)
    for n in (1,2):
        a,b,c = [e[n] for e in bands]
        for k,v in enumerate([(a+2*b+c)/4,(a-c)/2,(a-2*b+c)/4]):
            if k>n:
                assert abs(v)<2e-13
                continue
            term = f" cos{k}"
            def key(name):
                return model,name+term,n
            if x*y==0:
                values[key("J10" if x else "J01")] = v
            else:
                pure = x**n*values[key("J10")]+y**n*values[key("J01")]
                if n==2 and x==y:
                    values[key("J11")] = v-pure
                else:
                    mixed = x*y*values[key("J11")] if n==2 else 0
                    assert abs(v-pure-mixed)<2e-13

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
