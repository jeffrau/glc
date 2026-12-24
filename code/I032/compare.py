import csv
import json
from hashlib import sha256

# Verify the physical keys, multiplicities and allowances in any row order.
# Published values remain editable so discrepancies can be tested.
value_fields = set(['source'])
inventory = {
    "reference.csv": "768710b47488e13b0e30e9f25a3c8a191dd9530c1ac3aae1717405ede0ce1647"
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

# Eq. (2.1) uses y², Eq. (2.2) uses y. Pauli units give four times a spin correlator.
assert max(map(abs, data["zz"][1::2]))<2e-13
# Axial symmetry makes the x and y terms of Eq. (1.3) equal.
assert abs(data["yy"][0]-.25)<2e-13

with open("comparison.csv","w",newline="") as f:
    out = csv.DictWriter(f,list(rows[0])+["actual","residual","status","one_component"])
    out.writeheader()
    for row in rows:
        m, o, n = row["model"], row["observable"], int(row["power"])
        a = float(4*(data["zz"][2*n] if o=="Szz" else 2*data["yy"][n]))
        diff = a-float(F(row["source"]))
        assert np.isfinite(a)
        out.writerow(dict(row,actual=a,residual=diff,one_component=a/2 if o=="Splusminus" else "",status="match" if abs(diff)<=float(row["tolerance"]) else "mismatch"))
