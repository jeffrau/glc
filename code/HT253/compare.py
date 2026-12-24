import csv
import json
from hashlib import sha256

# Verify the physical keys, multiplicities and allowances in any row order.
# Published values remain editable so discrepancies can be tested.
value_fields = set(['source'])
inventory = {
    "reference.csv": "da9b17d08b7e7b8eb18a1dff7116b882cfdcd400afc36bb115fa8cb42a33bd1a"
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


"""Eq. (3.18) and the second temperature derivative giving the specific heat."""
import csv, json
from fractions import Fraction

data=json.load(open("result.json"))
rows=list(csv.DictReader(open("reference.csv")))
with open("comparison.csv","w") as f:
    w=csv.DictWriter(f,list(rows[0])+["actual","residual","status"])
    w.writeheader()
    for r in rows:
        n=int(r["power"])
        z=data[r["model"]][n]
        value=n*(n-1)*z if r["observable"]=="C" else z+1.25*(n==1)
        diff=value-float(Fraction(r["source"]))
        w.writerow(dict(r,actual=value,residual=diff,status="match" if abs(diff)<=float(r["tolerance"]) else "mismatch"))
