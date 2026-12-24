import math, csv, json
import csv
import json
from hashlib import sha256

# Verify the physical keys, multiplicities and allowances in any row order.
# Published values remain editable so discrepancies can be tested.
value_fields = set(['source'])
inventory = {
    "reference.csv": "5312d0e066bba35c60101f218ddb292d4b81ee2de9202d416daacf99fa07db18"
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


from fractions import Fraction
import csv, json

with open("result.json") as f:
    data = json.load(f)
with open("reference.csv") as f:
    targets = list(csv.DictReader(f))

results = []
for row in targets:
    name, obs, n = row["model"], row["observable"], int(row["power"])
    if name.endswith("_weak"):
        # Table 3 uses power n/2 of λ².
        name = name.split("_")[0]
        if obs in ("energy", "M"):
            series = data[name+"_EM"][int(obs=="M")]
        else:
            series = data[name+"_"+obs]
        actual = series[n]
    else:
        series = data[name][obs]
        if n >= len(series):
            extension = {"sc":"sc10", "bcc":"bcc9", "fcc":"fcc8"}[name]
            series = data[extension][obs]
        actual = series[n]
    if isinstance(actual, str):
        delta = Fraction(actual) - Fraction(row["source"])
        tolerance = Fraction(row["tolerance"])
    else:
        delta = actual - float(Fraction(row["source"]))
        tolerance = float(row["tolerance"])
    status = "match" if abs(delta) <= tolerance else "mismatch"
    results.append(dict(row, actual=actual, residual=delta, status=status))

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=results[0])
    writer.writeheader()
    writer.writerows(results)
