import csv
import json
from hashlib import sha256

# Verify the physical keys, multiplicities and allowances in any row order.
# Published values remain editable so discrepancies can be tested.
value_fields = set(['source'])
inventory = {
    "reference.csv": "a92070fcb75cc94ff71b1d1c6bbbdeae42e6a3a0361f67793cc3ccea7cb70728"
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

import glc
import math

with open("result.json") as f:
    data = json.load(f)
with open("reference.csv") as f:
    targets = list(csv.DictReader(f))

# Fig. 3 inset fit lines vs. the main panel, independent of the GLC data.
with open("normalization.json") as f:
    for line in json.load(f):
        x0, x1 = line["inset_x"]
        y0, y1 = line["inset_y"]
        slope = (y1-y0) / math.log(x1/x0)
        assert abs(slope/2-line["main_minus_a"]) < line["main_width"]

curves = {k:glc.NLCEEntanglement(v) for k,v in data.items()}
results = []
for row in targets:
    n = int(row["power"])
    name = row["observable"]
    family,code = name.split("_")
    if family=="field":
        h = round(1000*float(row["x"]))
        actual = curves[f"open_corner_{h}"].entropy(2).at_order(n)[0]
    elif family=="critical":
        actual = curves["open_corner_3044"].entropy(int(code)).at_order(n)[0]
    else:
        actual = curves[f"open_line_{code}"].entropy(1).at_order(n)[0]
    # Raw corner curves sum two right angles. The line stays per unit length.
    single = actual if family != "line" else ""
    if family != "line":
        actual *= 2
    delta = actual - float(row["source"])
    status = "match" if abs(delta) <= float(row["tolerance"]) else "mismatch"
    results.append(dict(row,actual=actual,residual=delta,status=status,one_corner=single))

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=results[0])
    writer.writeheader()
    writer.writerows(results)
