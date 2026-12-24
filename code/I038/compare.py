import csv
import json
from hashlib import sha256

# Verify the physical keys, multiplicities and allowances in any row order.
# Published values remain editable so discrepancies can be tested.
value_fields = set(['source'])
inventory = {
    "reference.csv": "c5b155192ebdbcf8c735ae1bbcc2d5995d0865ad2bc8803fdbb551365b4070fe"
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
data = json.load(open("result.json"))
rows = list(csv.DictReader(open("reference.csv")))

labels = {"a":"log_partition", "c":"susceptibility_0_0", "d":"susceptibility_1_1",
          "e":"energy","M":"observable"}
with open("comparison.csv","w",newline="") as f:
    writer = csv.DictWriter(f,list(rows[0])+["actual","exact","residual","status"])
    writer.writeheader()
    for row in rows:
        m,o,n = row["model"],row["observable"],int(row["power"])
        # Multiplication by T removes one power of beta from the susceptibility.
        k = n+int(o in ["c","d"])
        a = F(data[m][labels[o]+"_per_site"]["coefficients"][k])
        delta = a-F(row["source"])
        status = "match" if abs(delta)<=F(row["tolerance"]) else "mismatch"
        writer.writerow(dict(row,actual=float(a),exact=str(a) if m!="three" else str(data[m][labels[o]+"_per_site"]["coefficients"][k]),residual=float(delta),status=status))
