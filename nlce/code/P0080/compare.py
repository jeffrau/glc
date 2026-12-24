import csv
import json
from hashlib import sha256

# Verify the physical keys, multiplicities and allowances in any row order.
# Published values remain editable so discrepancies can be tested.
value_fields = set(['source'])
inventory = {
    "reference.csv": "646496c257df73f8eaa61ba8e0ab4e9066c3eced47c5fcadec0210070bd75c4a",
    "uniform.csv": "834df3ef66fbd7b5f6906b26088ba2654f42ca8bd58297b1979c61bfc25d288e"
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

import numpy as np

with open("result.json") as f:
    data = json.load(f)
with open("reference.csv") as f:
    targets = list(csv.DictReader(f))

with open("temperatures.json") as f:
    T = json.load(f)
with open("squares.json") as f:
    Ts = json.load(f)["T"]
results = []
for row in targets:
    n = int(row["power"])
    j = (Ts if row["observable"]=="entropy" else T).index(float(row["x"]))
    actual = data[row["model"]+str(n)][j]
    delta = actual - float(row["source"])
    status = "match" if abs(delta) <= float(row["tolerance"]) else "mismatch"
    results.append(dict(row, actual=actual, residual=delta, status=status))

with open("uniform.json") as f:
    spec = json.load(f)
with open("uniform.csv") as f:
    refs = list(csv.DictReader(f))
for row in refs:
    key, n = row["model"], int(row["component"])
    j = spec["jobs"][key]["T"].index(float(row["temperature"]))
    terms = enumerate(spec["weights"][row["series"]])
    weights = [(str(i),w) for i,w in terms if w]
    # Subtract within each replicate to retain covariance across clusters.
    estimates = [sum(w*run[i][n][j] for i,w in weights) for run in data["uniform"][key]]
    y = np.mean(estimates) + (np.log(2.) if n==1 else 0.)
    se = np.std(estimates,ddof=1)/np.sqrt(len(estimates))
    results.append(dict(row,actual=y,residual=y-float(row["source"]),calculation_se=se,status="ungraded"))

# Tables III and IV. Predicted energy SE for the two sample counts at T = 1.
with open("propagation.json") as f:
    plan = json.load(f)
for order, weights in plan["weights"].items():
    variance = sum(a*a*data["variance"][g]/np.array(plan["graphs"][g]["M"])
                   for g,a in weights.items())
    print(order, *np.sqrt(variance))

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in results for k in r)))
    writer.writeheader()
    writer.writerows(results)
