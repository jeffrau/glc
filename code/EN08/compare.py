import math, csv, json
from fractions import Fraction

import csv
import json
from hashlib import sha256

# Verify the physical keys, multiplicities and allowances in any row order.
# Published values remain editable so discrepancies can be tested.
value_fields = set(['source'])
inventory = {
    "reference.csv": "d89c681e958699a9d7085dfa291783e53d1c488ab72f44feed755be2a20d11c2"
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


"""Logarithmic negativity per cut, in nats. L counts physical sites."""
import csv
import json
from math import comb
import glc

with open("result.json") as f:
    raw = json.load(f)
    data = raw["chains"]
with open("reference.csv", newline="") as f:
    rows = list(csv.DictReader(f))

square = {(n,J): v[0] for J,orders,sums in raw["ground"] for n,v in zip(orders,sums) if n>=7}
for row in rows:
    if row["model"] == "Square Ising":
        y = square.pop((int(row["power"]), float(row["x"])))
        delta = y - float(row["source"])
        row.update(actual=y, residual=delta, status="match" if abs(delta)<=float(row["tolerance"]) else "outside")
        continue
    run = data[row["model"]]
    L, x = int(row["power"]), float(row["x"])
    label = row["observable"]
    if "β=" in label:  # Figs. .4 and .5 scan L at fixed beta.
        assert L == x
        beta = float(label.split("=")[1])
    else:
        beta = x
    j = run["betas"].index(beta)

    # An n-site open interval has n-m+1 embeddings of a shorter interval of length m.
    weights, sums = [0.,0.], [0.,0.]
    for n in range(2,L+1):
        cut = run["intervals"][n-2][j]["cuts"]
        assert len(cut) == n-1
        weights.append(sum(cut) - sum((n-m+1)*weights[m] for m in range(2,n)))
        sums.append(sum(weights))

    value = sums[L]
    if "Euler" in label and L >= 4:
        value = glc.euler(increments=weights, start=4)
        # The fourth increment starts the binomial average of partial sums.
        k = L-3
        check = sum(comb(k,i)*sums[i+3] for i in range(k+1))/2**k
        assert abs(check-value) < 1e-10
    residual = value - float(row["source"])
    status = "match" if abs(residual) <= float(row["tolerance"]) else "outside"
    row.update(actual=value, residual=residual, status=status)

assert not square
with open("comparison.csv", "w", newline="") as f:
    out = csv.DictWriter(f, fieldnames=rows[0])
    out.writeheader()
    out.writerows(rows)
