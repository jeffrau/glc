import math, csv, json
from fractions import Fraction

import csv
import json
from hashlib import sha256

# Verify the physical keys, multiplicities and allowances in any row order.
# Published values remain editable so discrepancies can be tested.
value_fields = set(['source'])
inventory = {
    "reference.csv": "ad727b47a606a78cc82c2edd6d9c74e2c5fbfe9a19c5eb574e174e0b25a7e67e"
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

import json, csv

def series(result, key):
    return result["series"][key+"_per_site"]["coefficients"]

data = json.load(open("result.json"))
references = list(csv.DictReader(open("reference.csv")))
keys = [(r["model"], r["observable"], int(r["power"])) for r in references]
values = {}
chain = {}
for label in ("Cl", "Ct"):
    pair, = data["chain_r4_"+label]["static_structure"]["correlations"]
    assert pair["delta"] == [2,0,0]
    chain[label] = [4*x for x, y in pair["coefficients"]]
    for x, y in pair["coefficients"]:
        assert abs(y)<1e-12
for key in keys:
    model, obs, n = key
    if obs.endswith(" nearest"):
        # Hellmann–Feynman at fixed longitudinal exchange.
        z = 4 if "square" in model else 6
        e = series(data[model], "energy")
        cl = 8*(1-n)*e[n]/z
        ct = 4*(n+1)*e[n+1]/z if n+1 < len(e) else 0
        x = {"Cl": cl, "Ct": ct, "C": cl+2*ct}[obs.split()[0]]
    elif model == "chain_r4":
        x = chain["Cl"][n]+2*chain["Ct"][n] if obs == "C" else chain[obs][n]
    elif obs == "C":
        x = (series(data[model+"_Cl"], "observable")[n]
             + 2*series(data[model+"_Ct"], "observable")[n])
    else:
        x = series(data[model], "observable")[n]
    values[key] = x

comparisons = []
for row in references:
    actual = float(values[row["model"], row["observable"], int(row["power"])])
    source = float(row["source"])
    residual = actual - source
    tolerance = float(row["tolerance"])
    status = "match" if abs(residual) <= tolerance else "mismatch"
    comparisons.append(dict(row, actual=actual, residual=residual, status=status))

with open("comparison.csv","w") as f:
    w = csv.DictWriter(f,list(comparisons[0]))
    w.writeheader()
    w.writerows(comparisons)
