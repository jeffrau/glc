import csv
import json
from hashlib import sha256

# Verify the physical keys, multiplicities and allowances in any row order.
# Published values remain editable so discrepancies can be tested.
value_fields = set(['source'])
inventory = {
    "field10-reference.csv": "12adf1a5e6c8d492f08ed8d0169643de6db6470f52a6b88ffaefd808675c4c08",
    "sites16-reference.csv": "a87a21eeca38248f255631359fe28b2705a2752e64c80c1f5eab789416d46fd5"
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

import math, csv, json
from fractions import Fraction

def key(row):
    return (row['model'], row['observable'], int(row['power']))

def check_field10():
    import csv, json, math
    from fractions import Fraction

    with open("result.json") as f:
        data = json.load(f)["field10"]
    with open("field10-reference.csv") as f:
        refs = list(csv.DictReader(f))
    values = {}

    for j, q in enumerate(("Gamma","K","M")):
        energy = data["energy"][j]
        xx, yy = data["weights"][j]
        for key, terms in (("E",energy),("Sxx",xx),("Syy",yy)):
            assert len(terms)==11
            for k,v in enumerate(terms):
                values["triangular_field",key+" "+q,k] = v
        for k in range(11):
            rhs = math.fsum(energy[a]*energy[b]*xx[k-a-b]/4 for a in range(k+1) for b in range(k-a+1))
            assert abs(rhs-yy[k]) < 2e-9

    assert len(values) == len(refs)
    with open("field10-comparison.csv", "w") as f:
        output = csv.DictWriter(f, fieldnames=list(refs[0])+["actual","residual","status"])
        output.writeheader()
        for r in refs:
            v = values[r["model"], r["observable"], int(r["power"])]
            delta = v - float(Fraction(r["source"]))
            assert math.isfinite(delta)
            status = "match" if abs(delta) <= float(r["tolerance"]) else "disputed"
            output.writerow(dict(r,actual=v,residual=delta,status=status))


check_field10()

def check_sites16():
    import csv, json, math
    from fractions import Fraction

    with open("result.json") as f:
        data = json.load(f)["sites16"]
    with open("sites16-reference.csv") as f:
        refs = list(csv.DictReader(f))
    values = {}

    for q, terms in zip(("Gamma","K","M"),data,strict=True):
        assert len(terms)==17 and all(abs(t)<1e-12 for t in terms[1::2])
        for k in range(0,17,2):
            values["triangular_ordered","E "+q,k] = terms[k]

    assert len(values) == len(refs)
    with open("sites16-comparison.csv", "w") as f:
        output = csv.DictWriter(f, fieldnames=list(refs[0])+["actual","residual","status"])
        output.writeheader()
        for r in refs:
            v = values[r["model"], r["observable"], int(r["power"])]
            delta = v - float(Fraction(r["source"]))
            assert math.isfinite(delta)
            status = "match" if abs(delta) <= float(r["tolerance"]) else "disputed"
            output.writerow(dict(r,actual=v,residual=delta,status=status))


check_sites16()
