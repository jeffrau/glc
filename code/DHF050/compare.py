import math, csv, json
from fractions import Fraction

import csv
import json
from hashlib import sha256

# Verify the physical keys, multiplicities and allowances in any row order.
# Published values remain editable so discrepancies can be tested.
value_fields = set(['source'])
inventory = {
    "reference.csv": "0f857dc7fe0813755656721b8d040631656ab9a91843f5f0c6fcf40f098efa17"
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


def read_csv(filename):
    with open(filename, encoding='utf-8', newline='') as stream:
        return list(csv.DictReader(stream))

def require(condition, message):
    if not condition:
        raise ValueError(message)

def write_csv(filename, rows):
    with open(filename, 'w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)

"""Pure Jx powers at Jy = 0 in Eqs. (12), (15) and (16)."""
import json
import math
from fractions import Fraction


with open("result.json", encoding="utf-8") as stream:
    data = json.load(stream)

require(len(data) == 6, "two parity sectors per spin")
values, rows = {}, []
for s in (1, 2, 3):
    plus, minus = data[f"{s}_plus"], data[f"{s}_minus"]
    require(len(plus) == len(minus) == 4*s+1, s)
    require(abs(plus[0]+s*s) < 2e-12, "strong bond energy per dimer")
    for n, (p, m) in enumerate(zip(plus, minus)):
        require(math.isfinite(p) and math.isfinite(m), (s, n))
        if n%2:
            require(max(abs(p), abs(m)) < 2e-12, ("odd power", s, n))
        # The effective Hamiltonian starts with −Jeff σx on each dimer.
        coupling = (m-p)/2
        if n < 4*s:
            require(abs(coupling) < 2e-12, ("early splitting", s, n))
        else:
            values[f"spin{s}", "Jx_only", n] = coupling
        rows.append(dict(spin=s, power=n, plus=p, minus=m, half_difference=coupling))
write_csv("sectors.csv", rows)

references = read_csv("reference.csv")
assert len(values) == len(references)

comparisons = []
for row in references:
    actual = values[row["model"], row["observable"], int(row["power"])]
    source = float(Fraction(row["source"]))
    residual = actual - source
    tolerance = float(row["tolerance"])
    status = "match" if abs(residual) <= tolerance else "mismatch"
    comparisons.append(dict(row, actual=actual, residual=residual, status=status))

write_csv("comparison.csv", comparisons)
