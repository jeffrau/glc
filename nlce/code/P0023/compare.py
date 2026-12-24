import math, csv, json
from fractions import Fraction

import math, csv, json
import csv
import json
from hashlib import sha256

# Verify the physical keys, multiplicities and allowances in any row order.
# Published values remain editable so discrepancies can be tested.
value_fields = set(['source'])
inventory = {
    "reference.csv": "30ee2aedba3244ff1df1d2fa3e557368c3f094bb278354b6dc9606750520e425"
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


import json, csv, math

with open("result.json") as f:
    data = json.load(f)
with open("reference.csv") as f:
    targets = list(csv.DictReader(f))

# Multiplicities include all proper embedded subclusters. Divide per trimer by three.
results = []
for row in targets:
    code = row["observable"]
    suffix = "_L%03d" % round(100*float(row["exchange"]))
    a = data["T1_000_L000"]
    b,c,d,e = [data[g+suffix] for g in ("T2_000","T3_001","T3_002","T3_003")]
    chain = [0,a,b-a,c-b]
    if "T4_001"+suffix in data:
        chain.append(data["T4_001"+suffix] - c)
    n = int(row["power"])
    if code == "full3":
        actual = (10*a-21*b+9*c+d+e)/3
    elif code == "reorg1":
        actual = (a-3*b+d+e)/3
    elif code == "reorg2":
        actual = (a-2*d-2*e+3*data["T4_008"+suffix])/3
    elif code == "weighted":
        actual = -{2:3,3:12,4:45}[n]*(chain[n]-chain[n-1])/3
    elif code.startswith("mag"):
        actual = abs(chain[n]-chain[n-1])/3
    elif code.endswith("d"):
        actual = (chain[n]-chain[n-1])/3
    else:
        actual = chain[n]/3
    delta = actual - float(row["source"])
    status = "match" if abs(delta) <= float(row["tolerance"]) else "mismatch"
    results.append(dict(row, actual=actual, residual=delta, status=status))
with open("comparison.csv","w",newline="") as f:
    writer = csv.DictWriter(f,fieldnames=results[0])
    writer.writeheader()
    writer.writerows(results)
