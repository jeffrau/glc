import csv
import json
from hashlib import sha256

# Verify the physical keys, multiplicities and allowances in any row order.
# Published values remain editable so discrepancies can be tested.
value_fields = set(['source'])
inventory = {
    "reference.csv": "d2051d759d29e506c717b65f3effe91ab78ad7a9d30af522f4e857fe8e150c59"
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
from fractions import Fraction

with open("result.json") as f:
    data = json.load(f)
M,E,chi = data["ground"]
data["square"] = {"M":M,"2E":[2*x for x in E],"chi/2":[x/2 for x in chi]}
I,*raw = data["raw"]
raman = data["B1g"] = {}
for p,series in enumerate(raw,1):
    # Divide by the total intensity as a power series, then rescale as printed.
    rho = raman[f"rho{p}"] = []
    for n,value in enumerate(series):
        rho.append((2**p*value-sum(rho[i]*I[n-i] for i in range(n)))/I[0])
a,b = raman["rho1"],raman["rho2"]
raman["4variance"] = [v-sum(a[i]*a[n-i] for i in range(n+1)) for n,v in enumerate(b)]
with open("reference.csv") as f:
    rows = list(csv.DictReader(f))
with open("comparison.csv","w",newline="") as f:
    w = csv.DictWriter(f,list(rows[0])+["actual","residual","status"])
    w.writeheader()
    for row in rows:
        a = data[row["model"]][row["observable"]][int(row["power"])]
        diff = a - float(Fraction(row["source"]))
        w.writerow(dict(row,actual=a,residual=diff,
                        status="match" if abs(diff)<=float(row["tolerance"]) else "mismatch"))
