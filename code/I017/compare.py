import csv
import json
from hashlib import sha256

# Verify the physical keys, multiplicities and allowances in any row order.
# Published values remain editable so discrepancies can be tested.
value_fields = set(['source'])
inventory = {
    "reference.csv": "66d2ac64090cc0a81fdf8a5fc1ed85e133676b14488aac4df21d99dfe6fbca45"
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


from decimal import Decimal, getcontext
import csv, json
from fractions import Fraction

with open("result.json") as f:
    data = json.load(f)
with open("reference.csv") as f:
    targets = list(csv.DictReader(f))

values = {}
def terms(name, quantity="observable"):
    return data[name]["series"][quantity+"_per_site"]["coefficients"]

# Re-expand S = sum a_k(h) λ^k. The fixed-field grid is at λ = −j/1024.
# Lagrange products use decimal arithmetic to retain the small high derivatives.
getcontext().prec = 55
grid = {int(j): list(map(Decimal, v)) for j,v in data["grid"].items()}
S = [Decimal(0)]*len(grid[0])
for k in range(2,len(S)):
    nodes = [j for j in grid if len(grid[j]) > k]
    for j in nodes:
        poly = [grid[j][k]]
        for u in nodes:
            if u != j:
                poly = [(u*b+1024*a)/(u-j) for a,b in zip([0]+poly,poly+[0])]
        for n,v in enumerate(poly[:len(S)-k],k):
            S[n] += v

bulk = data["bosons_structure_S_sites"]["series"]
assert max(map(abs,bulk["static_structure_q0_probe0"]["coefficients"])) < 1e-10
for row in targets:
    model, obs, n = row["model"], row["observable"], int(row["power"])
    # (1−n)E_n is the unperturbed interaction plus the diagonal field.
    if model == "half":
        e, m = terms("stripe","energy")[n], 2*terms("stripe")[n]
        if obs == "S":
            x = float(S[n])
        elif obs == "energy":
            x = e + .875*(n == 0) - .125*(n == 1)
        elif obs == "pair":
            x = (3*terms("aa")[n] - ((1-n)*e+.125*m) + m)/2
        else:
            x = m  # The same-row density difference equals the order parameter.
    else:
        e, m = terms("bosons_m","energy")[n], terms("bosons_m")[n]
        if obs == "S":
            x = bulk["static_structure_q1_probe0"]["coefficients"][n]
        elif obs == "energy":
            x = e + 1.5*(n == 0)
        elif obs == "pair":
            x = (3*terms("bosons_pair")[n] - ((1-n)*e+.25*(n == 0)) + m)/2
        else:
            x = m
        x *= (-2)**n  # Transverse exchange is −2t.
    values[model, obs, n] = x

results = []
for row in targets:
    k = row["model"], row["observable"], int(row["power"])
    actual = values[k]
    delta = actual - float(Fraction(row["source"]))
    status = "match" if abs(delta) <= float(row["tolerance"]) else "mismatch"
    results.append(dict(row, actual=actual, residual=delta, status=status))

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=results[0])
    writer.writeheader()
    writer.writerows(results)
