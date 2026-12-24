import csv
import json
from hashlib import sha256

# Verify the physical keys, multiplicities and allowances in any row order.
# Published values remain editable so discrepancies can be tested.
value_fields = set(['source'])
inventory = {
    "reference.csv": "d8445bf65666c76e558a206b88ef36b079cc97455f988a6cfc60ff64ca07797f"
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


"""Eq. (46), published Eq. (71), and blue P55 traces of Fig. 3."""
import csv, json
from fractions import Fraction as F
import glc

raw = json.load(open("result.json"))
fits = {}
for d in (1,2,3,10):
    # Exchange magnitude 2, susceptibility with respect to the Zeeman energy.
    c = [float(F(v)*F(2,10)**(n-1)) for n,v in enumerate(raw[f"chi_{d}_-1"])]
    assert len(c)==11 and c[:2]==[0,.25]
    fits[f"chi{d}"] = glc.Series(c).pade(5,5)
rows = list(csv.DictReader(open("reference.csv")))
with open("comparison.csv","w") as f:
    w = csv.DictWriter(f,list(rows[0])+["actual","residual","status"])
    w.writeheader()
    for row in rows:
        if row["x"]:
            v = fits[row["observable"]].evaluate(1/float(row["x"]))
            diff = v-float(row["source"])
            status = "ungraded"
        else:
            k = int(row["power"])+1
            v = -F(raw[row["model"]][k])/4**k
            diff = v-F(row["source"])
            status = "mismatch" if diff else "match"
        w.writerow(dict(row,actual=v,residual=diff,status=status))
