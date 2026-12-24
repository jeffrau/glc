import math, csv, json
import csv
import json
from hashlib import sha256

# Verify the physical keys, multiplicities and allowances in any row order.
# Published values remain editable so discrepancies can be tested.
value_fields = set(['source'])
inventory = {
    "reference.csv": "c67a04846d32baccd2df771be83e05373ab70753a2a7a2455fffd15ba92d62a2"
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

values = {}
def series(m,o,seq):
    values.update({(m,o,n):v for n,v in enumerate(seq)})

import numpy as np
# Restore one frozen stabilizer and divide by the two physical links per vertex.
series("z","e_link",[(Fraction(v)-(Fraction(1,2) if n==0 else 0))/2
                     for n,v in enumerate(data["z"]["energy"])])
series("z","gap",map(Fraction,data["z"]["gap"]))
series("strong","energy",[a/6 for a in data["strong_3_energy"][0]])
series("strong","gap",min(b["energy"] for b in data["strong_3_gap"][1]))
# At total degree four or six, one species has to appear on a
# doubled edge. The other can return by doubling edges or by a
# square. Connected mixed supports fit in four star rows. Taking
# the difference of consecutive strip widths counts every such
# support once. The pure terms need larger strips and are omitted.
for n in (4,6):
    t = [0,.5,1,1.5,2]
    a = [(data[f"4_{u}"][n]-data[f"3_{u}"][n])/2 for u in t]
    matrix = np.vander(np.square(t), n//2+1, increasing=True)
    coeff = np.linalg.solve(matrix[:-1][:n//2+1],a[:n//2+1])
    assert np.max(abs(matrix @ coeff - a)) < 1e-10
    for j in range(1,n//2):
        values["mixed",f"x{2*j}",n] = coeff[j]

results = []
for row in targets:
    m, o, n = row["model"], row["observable"], int(row["power"])
    value = values[m,o,n]
    source = Fraction(row["source"])
    if isinstance(value, Fraction):
        delta = value - source
    else:
        delta = value - float(source)
    status = "match" if abs(delta) <= float(row["tolerance"]) else "mismatch"
    results.append(dict(row, actual=value, residual=delta, status=status))

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=results[0])
    writer.writeheader()
    writer.writerows(results)
