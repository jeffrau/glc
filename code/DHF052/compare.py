import math, csv, json
from fractions import Fraction

import csv
import json
from hashlib import sha256

# Verify the physical keys, multiplicities and allowances in any row order.
# Published values remain editable so discrepancies can be tested.
value_fields = set(['source'])
inventory = {
    "base-reference.csv": "6a404694f82a5770f09d047be13ff4acaa8c6b8bb45f4192987013f6f52d7e8c",
    "binding-reference.csv": "3a6bdd34bf36fb1a0b1d1efa2bc17df7cca5449f90d24fbc084bd563d3f9015d"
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

def check_base():
    import csv, json, math
    from fractions import Fraction
    import glc

    with open("result.json") as f:
        data = json.load(f)["base"]
    values = {}

    for j, q in enumerate(["pi","zero"]):
        for kind, channel in [("one","one_particle_weight"), ("total","static_structure")]:
            s = data[f"{channel}_q{j}_probe0"]
            assert s["known_order"] == 8
            for n, x in enumerate(s["coefficients"]):
                # Spin rotation symmetry gives the transverse weight from the z response.
                values["heisenberg_bilayer",kind+"_"+q,n] = 2*x

    with open("base-reference.csv") as f:
        refs = list(csv.DictReader(f))
    rows = []
    for row in refs:
        key = row["model"], row["observable"], int(row["power"])
        actual = values[key]
        residual = float(actual) - float(Fraction(row["source"]))
        assert math.isfinite(residual)
        status = "match" if abs(residual) <= float(row["tolerance"]) else "mismatch"
        rows.append(dict(row, actual=actual, residual=residual, status=status))
    with open("base-comparison.csv", "w", newline="") as f:
        out = csv.DictWriter(f, fieldnames=rows[0])
        out.writeheader()
        out.writerows(rows)


check_base()

def check_binding():
    import csv, json, math
    from fractions import Fraction
    import glc

    with open("result.json") as f:
        data = json.load(f)["binding"]
    values = {}

    bands, levels = data
    g, m, d, x = [b["branches"][0]["energy"] for b in bands]
    assert all(max(c,l) < 1e-10 for _,_,c,l in levels)
    assert [p[0] for p in levels] == [2,10,3,3]
    # The triplets first split at second order. Keep that ordering at higher powers.
    s, q, *t = [p[1] for p in levels]
    t.sort(key=lambda branch: branch[2])
    for k in range(len(g)):
        low, high = g[k]+m[k], 2*d[k]
        values["pair_pi","singlet",k] = low-s[k]
        values["pair_pi","triplet1",k] = low-t[0][k]
        values["pair_pi","triplet2",k] = low-t[1][k]
        values["pair_pi","quintet",k] = q[k]-high

    with open("binding-reference.csv") as f:
        refs = list(csv.DictReader(f))
    rows = []
    for row in refs:
        key = row["model"], row["observable"], int(row["power"])
        actual = values[key]
        residual = float(actual) - float(Fraction(row["source"]))
        assert math.isfinite(residual)
        status = "match" if abs(residual) <= float(row["tolerance"]) else "mismatch"
        rows.append(dict(row, actual=actual, residual=residual, status=status))
    with open("binding-comparison.csv", "w", newline="") as f:
        out = csv.DictWriter(f, fieldnames=rows[0])
        out.writeheader()
        out.writerows(rows)


check_binding()
